from helpers import prepare_train_dataset_qa 

# The outline and design is my own but  edited the code with help from ChatGPT-4 and co-pilot
# The code in this file was debugged with ChatGPT-4 to fix runtime errors 
# during training with TFIDF bias model some comments prompted by co-pilot

def prepare_train_debias_question_qa(examples, tokenizer, max_seq_length=None):
    """
    Tokenize only the questions for the bias model.
    Returns a dict with question_input_ids and question_attention_mask lists.
    """
    max_seq_length = max_seq_length or tokenizer.model_max_length
    questions = [q.lstrip() for q in examples["question"]]

    question_encodings = tokenizer(
        questions,
        truncation=True,
        padding="max_length",
        max_length=max_seq_length
    )

    return {
        "question_input_ids": question_encodings["input_ids"],
        "question_attention_mask": question_encodings["attention_mask"]
    }

def prepare_train_debias_context_qa(examples, tokenizer, max_seq_length=None):
    """
    Tokenize only the questions for the bias model.
    Returns a dict with question_input_ids and question_attention_mask lists.
    """
    max_seq_length = max_seq_length or tokenizer.model_max_length
    #contexts = [c.lstrip() for c in examples["context"]] JAG

    context_encodings = tokenizer(
        examples["context"],
        truncation=True,
        padding="max_length",
        max_length=max_seq_length
    )
    return {
        "context_input_ids": context_encodings["input_ids"],
        "context_attention_mask": context_encodings["attention_mask"]
    }

def append_debias_context_to_tokenized_data(tokenized_dataset, context_only_tokenized):
    """
    Append context-only features to the tokenized dataset in a memory-efficient way.
    Handles overflow (sample_mapping) and non-overflow cases.
    """
    sample_mapping = tokenized_dataset.get("overflow_to_sample_mapping", None)

    # Case 1: Overflow happened, map context to chunks
    if sample_mapping is not None:
        tokenized_dataset["context_input_ids"] = [
            context_only_tokenized["context_input_ids"][i] for i in sample_mapping
        ]
        tokenized_dataset["context_attention_mask"] = [
            context_only_tokenized["context_attention_mask"][i] for i in sample_mapping
        ]

    else:
        # Case 2 & 3: No overflow
        num_features = len(tokenized_dataset["input_ids"])
        num_contexts = len(context_only_tokenized["context_input_ids"])

        if num_features == num_contexts:
            # Simple 1:1 mapping
            tokenized_dataset["context_input_ids"] = context_only_tokenized["context_input_ids"]
            tokenized_dataset["context_attention_mask"] = context_only_tokenized["context_attention_mask"]

        else:
            # Repeat only as needed, building lists iteratively
            repeats = num_features // num_contexts
            remainder = num_features % num_contexts
            context_input_ids = []
            context_attention_mask = []
            for _ in range(repeats):
                context_input_ids.extend(context_only_tokenized["context_input_ids"])
                context_attention_mask.extend(context_only_tokenized["context_attention_mask"])

            if remainder > 0:
                context_input_ids.extend(context_only_tokenized["context_input_ids"][:remainder])
                context_attention_mask.extend(context_only_tokenized["context_attention_mask"][:remainder])

            tokenized_dataset["context_input_ids"] = context_input_ids
            tokenized_dataset["context_attention_mask"] = context_attention_mask

    return tokenized_dataset

def append_debias_features(tokenized_dataset, debias_features, feature_type: str):
    """
    Append context or question features to the tokenized dataset.
    Handles both overflow (sample_mapping) and non-overflow cases.
    
    Args:
        tokenized_dataset: Dict of main tokenized features.
        debias_features: Dict with keys '{feature_type}_input_ids' and '{feature_type}_attention_mask'.
        feature_type: 'context' or 'question'.
    """
    input_ids_key = f"{feature_type}_input_ids"
    attn_mask_key = f"{feature_type}_attention_mask"

    sample_mapping = tokenized_dataset.get("overflow_to_sample_mapping", None)
    
    if sample_mapping is not None:
        # Map debias features according to overflow chunks
        tokenized_dataset[input_ids_key] = [debias_features[input_ids_key][i] for i in sample_mapping]
        tokenized_dataset[attn_mask_key] = [debias_features[attn_mask_key][i] for i in sample_mapping]
    else:
        # Repeat debias features if needed
        num_features = len(tokenized_dataset["input_ids"])
        num_debias = len(debias_features[input_ids_key])

        repeats, remainder = divmod(num_features, num_debias)
        tokenized_dataset[input_ids_key] = debias_features[input_ids_key] * repeats + debias_features[input_ids_key][:remainder]
        tokenized_dataset[attn_mask_key] = debias_features[attn_mask_key] * repeats + debias_features[attn_mask_key][:remainder]

    # Sanity check
    assert len(tokenized_dataset["input_ids"]) == len(tokenized_dataset[input_ids_key]), f"{feature_type} input_ids mismatch"
    assert len(tokenized_dataset["input_ids"]) == len(tokenized_dataset[attn_mask_key]), f"{feature_type} attention_mask mismatch"

    return tokenized_dataset

def map_train_dataset_qa(batch, args, tokenizer):
    # Main QA tokenization
    tokenized = prepare_train_dataset_qa(batch, tokenizer, max_seq_length=getattr(args, "max_length", None))

    # Context-only
    context_only = prepare_train_debias_context_qa(batch, tokenizer, max_seq_length=getattr(args, "max_length", None))
    tokenized = append_debias_features(tokenized, context_only, "context")
    del context_only

    # Question-only
    question_only = prepare_train_debias_question_qa(batch, tokenizer, max_seq_length=getattr(args, "max_length", None))
    tokenized = append_debias_features(tokenized, question_only, "question")
    del question_only

    return tokenized

