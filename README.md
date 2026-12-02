# *TERA: Target-Conditioned Evidence Routing for Criminal Judicial Opinion Generation*

## Train Data

CAIL2018

## Start command

### Train script
```bash
CUDA_VISIBLE_DEVICES=0 bash tera/train.sh \
  --archive data/learned_v2_screened/experiment.zip \
  --model /mnt/yanghui/models/Qwen/Qwen3-4B \
  --output runs/tera_facts_cail_qwen3_4b_seed42
```

Use `--method <method-name>` to infer.
<method-name> can get from followings:
- tera
- direct
- statutory
- atts2s
- bart
- legalchainreasoner


### Train with different backbones
```bash
CUDA_VISIBLE_DEVICES=0 bash tera/train.sh infer \
  --method legalchainreasoner --cases data/cases_lcr.jsonl \
  --model <Llama-3.2-3B-path> \
  --checkpoint checkpoints/legalchainreasoner/checkpoint_epoch_0.pt \
  --knowledge data/lcr_knowledge.json --output runs/tera_infer_lcr_cases
```
