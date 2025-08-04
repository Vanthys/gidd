
torchrun --nnodes 1 --nproc_per_node 1 gidd/train.py --config-name gidd logging.run_name="my-gidd-wiki-bert" data.dataset_name=wikitext data.dataset_subset=wikitext-103-raw-v1 data.tokenizer_name=bert-base-uncased data.test_size=0

torchrun --nnodes 1 --nproc_per_node 1 gidd/train.py --config-name gidd logging.run_name="my-gidd-wiki2-bert-fast" data.dataset_name=wikitext data.dataset_subset=wikitext-2-raw-v1 data.tokenizer_name=bert-base-uncased data.test_size=0

torchrun --nnodes 1 --nproc_per_node 1 gidd/train.py --config-name gidd logging.run_name="my-gidd-wiki2-bert-fast" data.dataset_name=wikitext data.dataset_subset=wikitext-2-raw-v1 data.tokenizer_name=bert-base-uncased data.test_size=0 training.num_train_steps=1000 model.max_seq_len=256