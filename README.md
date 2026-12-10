# AI-360-Project

## Codebase Structure

```
.
├── configs
│   └── config.py                -- set up configs for torch
├── data                         -- mini version of mathwriting dataset
│   ├── mini_mathwriting_unstandardized.zip
│   └── mini_mathwriting.zip
├── logs                         -- stores training history
│   ├── densenet_full.txt
│   ├── densenet_mini.txt
│   └── hybrid_mini.txt
├── README.md
├── requirements.txt
├── scripts
│   ├── evaluate.py              -- NotImplemented
│   ├── plot_curves.py           -- curve plotter
│   ├── predict.py               -- NotImplemented
│   ├── train_all.py             -- all models trainer
│   └── train.py                 -- single model trainer
├── src
│   ├── data
│   │   ├── dataset.py           -- dataset handler?
│   │   ├── __init__.py
│   │   └── parser.py            -- dataset parser
│   ├── __init__.py
│   └── model
│       ├── decoder.py           -- decoder entry point
│       ├── densenet.py          -- DeseNet (baseline used by CoMER)
│       ├── encoder.py           -- encoder entry point
│       ├── hybrid.py            -- Hybrid CNN transformer
│       └── __init__.py
└── test.py                      -- tests
```
