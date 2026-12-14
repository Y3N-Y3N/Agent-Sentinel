# Agent-Sentinel
An agent which identifies network attacks when network data is fed into it. Trained on public network attack data from UNSW research.

This simple project demonstrates my understanding of machine learning and its applications.

Training data [here](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

**Docker boot up**

-- to be completed -- 

**Tech Stack:**

[Python 3.11 or newer](https://www.python.org/downloads/)

Pytorch:

Please install the version compatible with your GPU

Compatible with Intel:
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu

```
Compatible with Apple:
```
pip install torch torchvision torchaudio
```
Compatible with Cuda:
```
pip install torch torchvision torchaudio --index-url https://pytorch.org
```

Afterward, use the following command to load the dependencies into the virtual environment:
```
pip install pandas numpy scikit-learn
```