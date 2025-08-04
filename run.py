from hydra import initialize, compose
from gidd.data import get_dataloaders
from transformers import AutoTokenizer

with initialize(version_base=None, config_path="gidd/configs"):
    cfg = compose(config_name="gidd", overrides=["data.dataset_name=abisee/cnn_dailymail", "data.dataset_subset=3.0.0", "data.test_size=0", "data.tokenizer_name=bert-base-uncased", "data.conditioning_model_name=sentence-transformers/all-MiniLM-L6-v2", "data.condition_key=article", "data.target_key=highlights"])
tokenizer = AutoTokenizer.from_pretrained(cfg.data.tokenizer_name)
train_dl, _ = get_dataloaders(cfg, tokenizer)
batch = next(iter(train_dl))
print(batch) 
print()

print(batch.keys())