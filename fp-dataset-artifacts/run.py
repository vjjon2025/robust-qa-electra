import datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, \
    AutoModelForQuestionAnswering, Trainer, TrainingArguments, HfArgumentParser
import evaluate
from helpers import prepare_dataset_nli, prepare_train_dataset_qa, \
    prepare_validation_dataset_qa, QuestionAnsweringTrainer, compute_accuracy
import os
import json

NUM_PREPROCESSING_WORKERS = 2
from datasets import Dataset
import json

from custom_tokenization import map_train_dataset_qa
from functools import partial
from custom_train import train_qa_custom, evaluate_qa_custom
from tf_idf import TFIDFBiasQA, get_sentences_and_questions
import torch 

from electra_bias import ElectraForQuestionAnsweringWithBias
from transformers import ElectraConfig

#basic framework for this modeule was provided by the original fp-dataset-artifacts/run.py

# The project outline and design is  my own but edited the code with help from ChatGPT-4 and co-pilot
# The code in this file was debugged with ChatGPT-4 to fix runtime errors 
# during training with TFIDF bias model some comments and code snips were prompted by co-pilot/GPT


#SQUAD data sets doiwnlaoded from: https://worksheets.codalab.org/worksheets/0xc86d3ebe69a3427d91f9aaa63f7d1e7d/#
#Jia, Liang, and Chen (2017). Adversarial Examples for Evaluating Reading Comprehension Systems. https://arxiv.org/pdf/1707.07328
#copilot prompted to flatten squad json to hf dataset
def flatten_squad(raw_squad_file_path, description):
    """
    Converts raw SQuAD JSON to Hugging Face dataset format.
    """
    contexts, questions, answers, ids = [], [], [], []
    with open(raw_squad_file_path, "r", encoding="utf-8") as f:
        raw_squad = json.load(f)
    for article in raw_squad["data"]:
        for paragraph in article.get("paragraphs", []):
            context = paragraph.get("context", "")
            for qa in paragraph.get("qas", []):
                contexts.append(context)
                questions.append(qa.get("question", ""))
                ids.append(qa.get("id", ""))

                # Convert answers into the HF format
                ans_list = qa.get("answers", [])
                answers.append({
                    "text": [a["text"] for a in ans_list],
                    "answer_start": [a["answer_start"] for a in ans_list]
                })
    data_dict = {
        "context": contexts,
        "question": questions,
        "answers": answers,
        "id": ids}
    print(f"Created {description} toatal: {len(data_dict)} dataset with {len(contexts)} examples.")
    return Dataset.from_dict(data_dict)

def load_model_from_saved_dir_or_hf(args, training_args,task_kwargs):
    # Here we select the right model fine-tuning head
    model_classes = {'qa': AutoModelForQuestionAnswering,
                     'nli': AutoModelForSequenceClassification}
    model_class = model_classes[args.task]

    model_found = False
    model = None
    electra_bias_config = ElectraConfig.from_pretrained("google/electra-small-discriminator")
    tokenizer = None
    # Check if the fine-tuned model exists
    try:
        #HF saved model is a directory with config.json and checkpoints/electra-squad/model.safetensors(HF) 
        # (or pytorch_model.bin)
        os.listdir(training_args.output_dir)
        print(f"Loading fine-tuned saved model from {training_args.output_dir}")
        try:                
            if args.tfidf == 'yes':
                model = ElectraForQuestionAnsweringWithBias.from_pretrained( #used obly if tfidf is set to yes
                    training_args.output_dir,
                    config=electra_bias_config,
                    bias_loss_weight=0.1)
                print(f"====>Loading the saved TFIDF bias model {training_args.output_dir} in ")
            else:
                model = model_class.from_pretrained(training_args.output_dir)        
            print(f"====>Loading the saved model {training_args.output_dir} in ")
            model_found = True
            # Make tensor contiguous if needed https://github.com/huggingface/transformers/issues/28293
            if hasattr(model, 'electra'):
                for param in model.electra.parameters():
                    if not param.is_contiguous():
                        param.data = param.data.contiguous()
            tokenizer = AutoTokenizer.from_pretrained(training_args.output_dir, use_fast=True)
        except Exception as e:
            model_found = False
            print(f"Error loading the saved model: {e}")
    except FileNotFoundError:
        model_found = False

    if model_found is False:    
        print(f"No saved model found, loading base model {args.model} ")
        # Initialize the model and tokenizer from the specified pretrained model/checkpoint
        if args.tfidf == 'yes':
            e_model = ElectraForQuestionAnsweringWithBias.from_pretrained( #used obly if tfidf is set to yes
                args.model,
                config=electra_bias_config,
                bias_loss_weight=0.1) ##### JAG need to tune the bias_weight
            print(f"====>Loading the TFIDF bias model {args.model} in ")
        else:
            e_model = model_class.from_pretrained(args.model, **task_kwargs) 
        model = e_model
        # Make tensor contiguous if needed https://github.com/huggingface/transformers/issues/28293
        if hasattr(e_model, 'electra'): #UNDO IF SOME ISSUES
            for param in e_model.electra.parameters():
                if not param.is_contiguous():
                    param.data = param.data.contiguous()
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    print("Model and tokenizer loaded successfully.")
    return model, tokenizer

def tfidf_bias(args):
    if args.tfidf == 'no':
        return None
    tfidf_debias_model = None
    print("Building TF-IDF bias model... get q and s with {args.dataset}")
    tfidf_sent, tfidf_questions = get_sentences_and_questions(args.dataset)#train dataset
    print("NOT DONE Building getting TF-IDF q and s")
    tfidf_debias_model = TFIDFBiasQA(sentences=tfidf_sent, questions=tfidf_questions)
    del tfidf_sent, tfidf_questions
    return tfidf_debias_model

def main():
    argp = HfArgumentParser(TrainingArguments)
    # The HfArgumentParser object collects command-line arguments into an object (and provides default values for unspecified arguments).
    # In particular, TrainingArguments has several keys that you'll need/want to specify (when you call run.py from the command line):
    # --do_train
    #     When included, this argument tells the script to train a model.
    #     See docstrings for "--task" and "--dataset" for how the training dataset is selected.
    # --do_eval
    #     When included, this argument tells the script to evaluate the trained/loaded model on the validation split of the selected dataset.
    # --per_device_train_batch_size <int, default=8>
    #     This is the training batch size.
    #     If you're running on GPU, you should try to make this as large as you can without getting CUDA out-of-memory errors.
    #     For reference, with --max_length=128 and the default ELECTRA-small model, a batch size of 32 should fit in 4gb of GPU memory.
    # --num_train_epochs <float, default=3.0>
    #     How many passes to do through the training data.
    # --output_dir <path>
    #     Where to put the trained model checkpoint(s) and any eval predictions.
    #     *This argument is required*.

    argp.add_argument('--model', type=str,
                      default='google/electra-small-discriminator',
                      help="""This argument specifies the base model to fine-tune.
        This should either be a HuggingFace model ID (see https://huggingface.co/models)
        or a path to a saved model checkpoint (a folder containing config.json and pytorch_model.bin).""")
    argp.add_argument('--task', type=str, choices=['nli', 'qa'], required=True,
                      help="""This argument specifies which task to train/evaluate on.
        Pass "nli" for natural language inference or "qa" for question answering.
        By default, "nli" will use the SNLI dataset, and "qa" will use the SQuAD dataset.""")
    argp.add_argument('--dataset', type=str, default=None,
                      help="""This argument overrides the default dataset used for the specified task.""")
    argp.add_argument('--max_length', type=int, default=128,
                      help="""This argument limits the maximum sequence length used during training/evaluation.
        Shorter sequence lengths need less memory and computation time, but some examples may end up getting truncated.""")
    argp.add_argument('--max_train_samples', type=int, default=None,
                      help='Limit the number of examples to train on.')
    argp.add_argument('--max_eval_samples', type=int, default=None,
                      help='Limit the number of examples to evaluate on.')
    ####ADDED
    argp.add_argument('--eval_dataset', type=str, default=None,
        help="Optional separate evaluation dataset (json/jsonl or HF dataset id).") 
    argp.add_argument('--custom_trainer', type=str, default='no', choices=['yes', 'no'],
                      help='Custom trainer for QA task to handle long contexts.')
    argp.add_argument('--tfidf', type=str, default='no', choices=['yes', 'no'],
                      help='TFIDF bias model')
    argp.add_argument('--tfidf_eval', type=str, default='no', choices=['yes', 'no'],
                      help='TFIDF bias model')
    
    training_args, args = argp.parse_args_into_dataclasses()    
    for k, v in vars(args).items():
        print(f"ARGS:: {k}: {v}")
    # Or print nicely as a dictionary
    for k, v in vars(training_args).items():
        print(f"TRAINING ARGS:: {k}: {v}")
    tfidf_bias_model = tfidf_bias(args)
    # Dataset selection
    # IMPORTANT: this code path allows you to load custom datasets different from the standard SQuAD or SNLI ones.
    # You need to format the dataset appropriately. For SNLI, you can prepare a file with each line containing one
    # example as follows:
    # {"premise": "Two women are embracing.", "hypothesis": "The sisters are hugging.", "label": 1}
    if args.dataset.endswith('.json') or args.dataset.endswith('.jsonl'):
        dataset_id = None
        # Load from local json/jsonl file
        #JAG dataset = datasets.load_dataset('json', data_files=args.dataset)
        dataset = flatten_squad(args.dataset, "train")
        # By default, the "json" dataset loader places all examples in the train split,
        # so if we want to use a jsonl file for evaluation we need to get the "train" split
        # from the loaded dataset
        eval_split_not_used = 'train'
        #JAG eval_dataset = datasets.load_dataset('json', data_files=args.eval_dataset)
        eval_dataset = flatten_squad(args.eval_dataset, "eval")
        dataset = {'train': dataset, 'validation': eval_dataset}
    ##JAG REMOVED
        
    
    # NLI models need to have the output label count specified (label 0 is "entailed", 1 is "neutral", and 2 is "contradiction")
    task_kwargs = {'num_labels': 3} if args.task == 'nli' else {}

    model, tokenizer = load_model_from_saved_dir_or_hf(args, training_args, task_kwargs)

    # Select the dataset preprocessing function (these functions are defined in helpers.py)
    if args.task == 'qa':
        prepare_train_dataset = lambda exs: prepare_train_dataset_qa(exs, tokenizer)
        prepare_eval_dataset = lambda exs: prepare_validation_dataset_qa(exs, tokenizer)
    elif args.task == 'nli':
        prepare_train_dataset = prepare_eval_dataset = \
            lambda exs: prepare_dataset_nli(exs, tokenizer, args.max_length)
        print(f"This project implements qa but not nli hence exiting....")
        raise ValueError('Unsupported task name: {}'.format(args.task))
        return
        # prepare_eval_dataset = prepare_dataset_nli
    else:
        raise ValueError('Unrecognized task name: {}'.format(args.task))

    print("Preprocessing data... (this takes a little bit, should only happen once per dataset)")
    if dataset_id == ('snli',):
        # remove SNLI examples with no label
        dataset = dataset.filter(lambda ex: ex['label'] != -1)
    
    train_dataset = None
    #eval_dataset = None IS ALREADY SET JAG 
    train_dataset_featurized = None
    eval_dataset_featurized = None
    map_prepare_train_fn = partial(map_train_dataset_qa, args=args, tokenizer=tokenizer) #### JAG
    if training_args.do_train:
        train_dataset = dataset['train']
        if args.max_train_samples:
            train_dataset = train_dataset.select(range(args.max_train_samples))
        train_dataset_featurized = train_dataset.map(
            map_prepare_train_fn, #prepare_train_dataset, JAG
            batched=True,
            num_proc=NUM_PREPROCESSING_WORKERS,
            remove_columns=train_dataset.column_names
        )
    if training_args.do_eval:
        #eval_dataset = dataset[eval_split_not_used] #ALREADY SET ABOVE
        if args.max_eval_samples:
            eval_dataset = eval_dataset.select(range(args.max_eval_samples))
        eval_dataset_featurized = eval_dataset.map(
            prepare_eval_dataset,
            batched=True,
            num_proc=NUM_PREPROCESSING_WORKERS,
            remove_columns=eval_dataset.column_names
            #remove_columns=[c for c in eval_dataset.column_names if c not in ("id",)] 
        )
    
    #THIS CALL IS NOT NECESSARY JSUT TO LOOK AT TFIDF STATS THTAS ALL


    # Select the training configuration
    trainer_class = Trainer
    eval_kwargs = {}
    # If you want to use custom metrics, you should define your own "compute_metrics" function.
    # For an example of a valid compute_metrics function, see compute_accuracy in helpers.py.
    compute_metrics = None

    if args.tfidf == 'yes':
         print("Using TF-IDF bias model in Trainer ....")

    if args.task == 'qa':
        # For QA, we need to use a tweaked version of the Trainer (defined in helpers.py)
        # to enable the question-answering specific evaluation metrics
        trainer_class = QuestionAnsweringTrainer
        eval_kwargs['eval_examples'] = eval_dataset #JAG EVAL SET HERE
        metric = evaluate.load('squad')   # datasets.load_metric() deprecated
        compute_metrics = lambda eval_preds: metric.compute(
            predictions=eval_preds.predictions, references=eval_preds.label_ids)
    elif args.task == 'nli':
        compute_metrics = compute_accuracy
    

    # This function wraps the compute_metrics function, storing the model's predictions
    # so that they can be dumped along with the computed metrics
    eval_predictions = None
    def compute_metrics_and_store_predictions(eval_preds):
        nonlocal eval_predictions
        eval_predictions = eval_preds
        return compute_metrics(eval_preds)

    # Initialize the Trainer object with the specified arguments and the model and dataset we loaded above
    trainer = trainer_class(
        model=model,
        args=training_args,
        train_dataset=train_dataset_featurized,
        eval_dataset=eval_dataset_featurized,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_and_store_predictions
    )
    print("Training ....")
    # Train and/or evaluate
    if training_args.do_train:
        if args.task == 'qa' and args.custom_trainer == 'yes':
            print(f"Training ....with custom model for QA task .... ")
            train_qa_custom(
                model,
                tokenizer,
                train_dataset_featurized, #featurized train dataset 
                eval_dataset_featurized, #featurized eval dataset
                eval_dataset,
                epochs=int(training_args.num_train_epochs),
                batch_size=training_args.per_device_train_batch_size,
                lr=training_args.learning_rate,     
                device=training_args.device,
                bias_model=tfidf_bias_model if args.tfidf == 'yes' else None

            )
        else:   
            print(f"Training ....with standard Trainer ")
            trainer.train()
        print(f"Save trained model for QA task ....on {args.eval_dataset} tfidf:{args.tfidf}....")
        trainer.save_model()
        # If you want to customize the way the loss is computed, you should subclass Trainer and override the "compute_loss"
        # method (see https://huggingface.co/transformers/_modules/transformers/trainer.html#Trainer.compute_loss).
        #
        # You can also add training hooks using Trainer.add_callback:
        #   See https://huggingface.co/transformers/main_classes/trainer.html#transformers.Trainer.add_callback
        #   and https://huggingface.co/transformers/main_classes/callback.html#transformers.TrainerCallback

    print(f"evaluating ....evaluation for QA task ....on dataset:{args.eval_dataset} tfidf:{args.tfidf}....")
    if training_args.do_eval:
        if args.custom_trainer == 'yes':        
            print("Using custom Trainer evaluation ....")    
            evaluate_qa_custom(model, tokenizer, training_args.per_device_eval_batch_size, eval_dataset, eval_dataset_featurized)
        
        print("Using standard Trainer evaluation ....")
        results = trainer.evaluate(**eval_kwargs)

        # To add custom metrics, you should replace the "compute_metrics" function (see comments above).
        #
        # If you want to change how predictions are computed, you should subclass Trainer and override the "prediction_step"
        # method (see https://huggingface.co/transformers/_modules/transformers/trainer.html#Trainer.prediction_step).
        # If you do this your custom prediction_step should probably start by calling super().prediction_step and modifying the
        # values that it returns.

        print('Evaluation results:')
        print(results)

        os.makedirs(training_args.output_dir, exist_ok=True)

        with open(os.path.join(training_args.output_dir, 'eval_metrics.json'), encoding='utf-8', mode='w') as f:
            json.dump(results, f)

        with open(os.path.join(training_args.output_dir, 'eval_predictions.jsonl'), encoding='utf-8', mode='w') as f:
            if args.task == 'qa':
                #Get predictions from the model
                eval_predictions = trainer.predict(eval_dataset_featurized)  # use predict(), NOT evaluate()
                print("Evaluation metrics:....")
                for k, v in eval_predictions.metrics.items():
                    print(f"{k}: {v}")

                #Extract start and end logits
                start_logits = eval_predictions.predictions[0]  # shape: (num_examples, seq_len)
                end_logits   = eval_predictions.predictions[1]

                #Build predictions_by_id
                predictions_by_id = {}
                for i, example_id in enumerate(eval_dataset_featurized["example_id"]):
                    input_ids = eval_dataset_featurized["input_ids"][i]

                    start_idx = int(torch.argmax(torch.tensor(start_logits[i])))
                    end_idx   = int(torch.argmax(torch.tensor(end_logits[i])))

                    # Ensure indices are valid
                    start_idx = max(0, min(start_idx, len(input_ids)-1))
                    end_idx   = max(0, min(end_idx, len(input_ids)-1))

                    pred_text = tokenizer.decode(input_ids[start_idx:end_idx+1], skip_special_tokens=True)
                    predictions_by_id[example_id] = pred_text

                #JSONL with predicted answers                
                for example in eval_dataset:
                    example_with_prediction = dict(example)
                    example_with_prediction['predicted_answer'] = predictions_by_id[example['id']]
                    f.write(json.dumps(example_with_prediction))
                    f.write('\n')                
                #JAG predictions_by_id = {pred['id']: pred['prediction_text'] for pred in eval_predictions.predictions}
                #JAG for example in eval_dataset:
                #JAG     example_with_prediction = dict(example)
                #JAG     example_with_prediction['predicted_answer'] = predictions_by_id[example['id']]
                #JAG     f.write(json.dumps(example_with_prediction))
                #JAG     f.write('\n')
            else:
                for i, example in enumerate(eval_dataset):
                    example_with_prediction = dict(example)
                    example_with_prediction['predicted_scores'] = eval_predictions.predictions[i].tolist()
                    example_with_prediction['predicted_label'] = int(eval_predictions.predictions[i].argmax())
                    f.write(json.dumps(example_with_prediction))
                    f.write('\n')


if __name__ == "__main__":
    main()
