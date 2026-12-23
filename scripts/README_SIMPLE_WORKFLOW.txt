Pretrain + Fine-Tune workflow only

All main settings are inside each script in a CONFIG section.
You can edit values there directly (for example EPOCHS = 10).

1) Build metadata and labels:
python3 scripts/build_metadata.py

2) Create folder-based split:
python3 scripts/create_splits.py

3) Pretrain on unlabeled files:
python3 scripts/pretrain_autoencoder.py

4) Fine-tune on labeled train/val/test:
- Open `scripts/finetune.py`
- Set `PRETRAIN_CHECKPOINT_PATH` in CONFIG if you do not want auto-pick
- Run:
python3 scripts/finetune.py

Notes:
- Use labeled files only for validation and test.
- Do not augment validation/test.
