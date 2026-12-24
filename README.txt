DEBIAS MODEL TRAINING:
python run.py   --model google/electra-small-discriminator   --task qa  --output_dir ./checkpoints/electra-squad   --per_device_train_batch_size 16   --learning_rate 3e-5   --num_train_epochs 4   --max_length 380   --save_total_limit 2   --logging_steps 100 --fp16   --dataset data/squad_1_1_official_train.json --custom_trainer yes  --tfidf yes  --do_eval --eval_dataset data/squad_1_1_official_dev.json --do_train

TO RUN THE DEBIAS MODEL (train/test)
--custom_trainer yes
--tfidf yes
--eval_dataset eval-data-file 

DEBIA MODEL TRAINING:
python run.py   --model google/electra-small-discriminator   --task qa  --output_dir ./checkpoints/hf-electra-squad   --per_device_train_batch_size 16   --learning_rate 3e-5   --num_train_epochs 3   --max_length 380   --save_total_limit 2   --logging_steps 100 --fp16   --dataset data/squad_1_1_official_train.json  --custom_trainer yes --do_eval --eval_dataset data/squad_1_1_official_dev.json --do_train

Even to train the base model give the option:
--custom_trainer yes
--eval_dataset eval-data-file 
It does not invoke the custom trainer, but makes sure that the same evaluation path as debias model is used





