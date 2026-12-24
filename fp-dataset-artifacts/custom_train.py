import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForQuestionAnswering
from tqdm.auto import tqdm
from helpers import postprocess_qa_predictions, postprocess_qa_predictions_with_confidence
import numpy as np
from evaluate import load
from transformers import EvalPrediction
from torch.utils.data import DataLoader
import torch.nn as nn

from functools import partial
import torch
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from plot_results import compute_and_plot_confidence_histogram

# The outline and designis my own but edited the code with help from ChatGPT-4 and co-pilot
# The code in this file was debugged with ChatGPT-4 to fix runtime errors 
# during training with TFIDF bias model some comments and code snips were prompted by co-pilot/GPT

def collate_fn_train(batch):
    collated = {
        "input_ids": torch.tensor([x["input_ids"] for x in batch]),
        "attention_mask": torch.tensor([x["attention_mask"] for x in batch]),
        "start_positions": torch.tensor([x["start_positions"] for x in batch]),
        "end_positions": torch.tensor([x["end_positions"] for x in batch]),
        "context_start_index": torch.tensor([x["context_start_index"] for x in batch])
    }
    if "context_input_ids" in batch[0]:
        collated["context_input_ids"] = torch.tensor([x["context_input_ids"] for x in batch])
        collated["context_attention_mask"] = torch.tensor([x["context_attention_mask"] for x in batch])
    if "question_input_ids" in batch[0]:
        collated["question_input_ids"] = torch.tensor([x["question_input_ids"] for x in batch])
        collated["question_attention_mask"] = torch.tensor([x["question_attention_mask"] for x in batch])
    return collated

def collate_fn_eval(batch):
    return {
        "input_ids": torch.tensor([x["input_ids"] for x in batch]),
        "attention_mask": torch.tensor([x["attention_mask"] for x in batch]),
        "offset_mapping": [x["offset_mapping"] for x in batch],
        "example_id": [x["example_id"] for x in batch],
    }

def train_qa_custom(
    model,
    tokenizer,
    train_dataset_featurized, #featurized train dataset
    eval_dataset_featurized, #featurized eval dataset
    raw_eval_dataset,
    epochs=2,
    batch_size=8,
    lr=3e-5,
    device = None,
    bias_model = None #aasumed to be tfidf - only supportrfor now
):
    
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Custom training Using device:", device)
    bias_model_active = False if bias_model is None else True
    model.to(device)

    train_loader = DataLoader(train_dataset_featurized, batch_size=batch_size, shuffle=True, collate_fn=collate_fn_train)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    print(f"Number of  training batches per epoch: {len(train_loader)}, tarin entries: {len(train_dataset_featurized)} "
          f"evals entries: {len(eval_dataset_featurized)}")

    writer = SummaryWriter(log_dir="./logs/qa_bias_experiment")
    current_bias_weight = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        current_bias_weight = (epoch*2.0) if bias_model is not None else 0.0
        current_bias_weight = min(current_bias_weight, 6.0) #cap at 6.0

        print(f"\n===== Epoch {epoch+1}/{epochs} bias_weight: {current_bias_weight} (first epoch bias weight is noop) bias model active: {bias_model_active} =====")
        use_bias = (bias_model is not None) and (epoch > 0)  #use bias after first epoch
        for batch_inx, batch in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch+1}")):
            #print(list(batch.keys()))

            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            start_positions = batch["start_positions"].to(device)
            end_positions = batch["end_positions"].to(device)

            if (bias_model is not None) and use_bias:
                # TF-IDF bias probabilities
                contexts = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
                questions = tokenizer.batch_decode(batch["question_input_ids"], skip_special_tokens=True)
                bias_probs = bias_model.predict(contexts, questions).to(device)
                # You can integrate bias_probs into the model or loss function as needed
                # This is a placeholder for bias integration logic
            else:
                bias_probs = None

            if bias_model is not None:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions,
                    context_start_index=batch["context_start_index"],
                    bias_probs=bias_probs,
                    bias_loss_weight=current_bias_weight,
                )
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    start_positions=start_positions,
                    end_positions=end_positions
                )

            loss = outputs.loss
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  #avoid explodinggrads 1.0–1.5 recommended
            optimizer.step()

            total_loss += loss.item()
            #log per batch
            if batch_inx % 100 == 0:  # log every 100 batches
                step = epoch * len(train_loader) + batch_inx
                writer.add_scalar("Train/Loss", loss.item(), step)
                writer.add_scalar("Train/GradNorm", grad_norm, step)
                writer.add_scalar("Train/LR", optimizer.param_groups[0]['lr'], step)
                if bias_probs is not None:
                    with torch.no_grad():
                        # expand/pad TF-IDF bias to full seq_len
                        start_logits = outputs.start_logits
                        seq_len = start_logits.size(1)
                        bias_probs_full = torch.zeros_like(start_logits)
                        for i, start_idx in enumerate(batch["context_start_index"]):
                            bias_len = bias_probs[i].size(0)
                            bias_probs_full[i, start_idx:start_idx+bias_len] = bias_probs[i]
                        bias_probs_full = bias_probs_full / (bias_probs_full.sum(dim=-1, keepdim=True) + 1e-9)

                        start_dist = F.log_softmax(start_logits, dim=-1)
                        bias_loss_start = F.kl_div(start_dist, bias_probs_full, reduction="batchmean")
                        writer.add_scalar("Train/BiasLossStart", bias_loss_start.item(), step)
                        end_logits = outputs.end_logits
                        end_dist = F.log_softmax(end_logits, dim=-1)
                        bias_loss_end = F.kl_div(end_dist, bias_probs_full, reduction="batchmean")
                        writer.add_scalar("Train/BiasLossEnd", bias_loss_end.item(), step)


        print(f"Training loss: {total_loss:.4f}")
        #per epoch
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar("Train/AvgLossPerEpoch", avg_loss, epoch)
        writer.flush()

        evaluate_qa_custom(
            model=model,
            tokenizer=tokenizer,
            batch_size = batch_size,
            raw_eval_dataset=raw_eval_dataset,
            eval_dataset=eval_dataset_featurized,
            device=device            
        )

    return model, tokenizer

from collections import defaultdict, OrderedDict
from evaluate import load

def evaluate_qa_custom(model, tokenizer, batch_size, raw_eval_dataset, eval_dataset, device = None):
    
    all_start_logits = []
    all_end_logits = []
    
    model.to(device)    
    model.eval()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    #dict_keys(['input_ids', 'attention_mask', 'offset_mapping', 'example_id'])
    print(f"Custom eval Eval Dataset keys for confidence map only: {eval_dataset[0].keys()}")

    # Make sure your collate_fn_eval returns input_ids, attention_mask, example_id
    eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn_eval)

    print(f"Number of evaluation batches: {len(eval_loader)}, evaluation entries: {len(eval_dataset)}, " 
          f"len raw eval dataset: {len(raw_eval_dataset)}")
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

            all_start_logits.append(outputs.start_logits.cpu().numpy())
            all_end_logits.append(outputs.end_logits.cpu().numpy())

    #concat into shape [num_features, seq_len]
    all_start_logits = np.concatenate(all_start_logits, axis=0)
    all_end_logits = np.concatenate(all_end_logits, axis=0)

    #convert logits to predicted answer text
    predictions, confidences = postprocess_qa_predictions_with_confidence(
        examples=raw_eval_dataset,
        features=eval_dataset,
        predictions=(all_start_logits, all_end_logits),
    )

    # For metric computation
    # Format predictions for the metric
    # Convert predictions into list of dicts (as HF does)
    formatted_predictions = [
        {"id": qid, "prediction_text": text}
        for qid, text in predictions.items()
    ]

    references = [
        {"id": ex["id"], "answers": ex["answers"]}
        for ex in raw_eval_dataset
    ]

    # Load SQuAD metric (v1 or v2)
    squad_metric = load("squad")  # change to "squad_v2" if your dataset has unanswerable questions

    metrics = squad_metric.compute(predictions=formatted_predictions, references=references) #COMMENTED OUT AS CONFIDENCE IS ADDED 

    ########################
    # Use metric's internal compute method to check correctness per example
    right_conf = []
    wrong_conf = []

    for pred in formatted_predictions:
        qid1 = pred["id"]
        prediction_text = pred["prediction_text"]
        reference = [r for r in references if r["id"] == qid1][0]

        # Use metric.compute with a single prediction to check correctness
        result = squad_metric.compute(predictions=[pred], references=[reference])
        is_correct = result["exact_match"] == 100  # EM is 100 if correct, 0 if not

        # Map confidence
        confidence = confidences[qid1]
        if is_correct:
            right_conf.append(confidence)
        else:
            wrong_conf.append(confidence)    
    compute_and_plot_confidence_histogram(
        right_ans_conf=right_conf,
        wrong_ans_conf=wrong_conf,
        output_dir="plots")

    ######################
    
    # Safely print metrics
    exact = metrics.get("exact", metrics.get("exact_match", None))
    f1 = metrics.get("f1", metrics.get("f1", None))

    if exact is not None and f1 is not None:
        print("Eval EM:   accuracy: ", exact, exact/float(100.0))
        print("Eval F1:", f1)
    else:
        if use_log is True:
            print("Metric keys returned:", metrics.keys())
            print("Eval metrics may be missing 'exact' or 'f1'")

    print("--------------------------------")
    # Wrap predictions in EvalPrediction for compatibility with HF Trainer style
    eval_pred = EvalPrediction(
        predictions=np.array(formatted_predictions, dtype=object),  # object array since dicts
        label_ids=None  # QA has no label_ids here
    )


    return metrics, eval_pred


