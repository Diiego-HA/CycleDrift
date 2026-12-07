"""Paper defaults (Sec. 4.1, Tab. S1) and the dataset registry."""

# Training recipe, identical for every dataset.
FEATURES = 'mae640'            # drifting feature extractor: mae640 | mae256 | dinov2
LAMBDA_CYC = 100.0             # cycle-consistency weight
LAMBDA_LAT = 50.0              # code-recovery weight (CycleDrift-Z)
CODEBOOK_SIZE = 64             # C, codes per direction (CycleDrift-Z)
BATCH_SIZE = 64                # sources per direction and step (= negatives)
NUM_POSITIVES = 128            # target samples per direction and step
STEPS = 30000
LR = 4e-4
BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.01
WARMUP_FRAC = 0.1              # linear warm-up over the first 10% of the steps, then constant
GRAD_CLIP = 2.0                # max gradient norm, per generator
EMA_DECAY = 0.999
SEED = 42
IMAGE_SIZE = 256

# Translation of the test splits (CycleDrift-Z: NUM_CODES_EVAL translations per input, one code each).
NUM_CODES_EVAL = 10
CODE_SEP = '__z'               # CycleDrift-Z files: <stem>__z00.png ... <stem>__z09.png

# Datasets: trainA/ trainB/ testA/ testB under <data_root>/<name>/. AB translates A -> B.
# code_domains: the output domains that receive a code in CycleDrift-Z (Edges2Shoes and SAR2RGB: only the photo domain B,
# since edges and SAR images are one-to-one given the photo).
DATASETS = {
    'afhq_cat2dog':         {'A': 'cat',   'B': 'dog',    'code_domains': 'AB'},
    'afhq_dog2wild':        {'A': 'dog',   'B': 'wild',   'code_domains': 'AB'},
    'celebahq_male2female': {'A': 'male',  'B': 'female', 'code_domains': 'AB'},
    'edges2shoes':          {'A': 'edges', 'B': 'shoes',  'code_domains': 'B'},
    'sar2rgb':              {'A': 'sar',   'B': 'rgb',    'code_domains': 'B'},
}
