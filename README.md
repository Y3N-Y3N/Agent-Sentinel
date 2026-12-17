# Agent-Sentinel
An agent which identifies network attacks when network data is fed into it. Trained on public network attack data from UNSW research. This simple project demonstrates my understanding of machine learning and its applications.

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

Please note, if you would like to use testcapture.py you must use your own pcap file.

**References**

1. Moustafa, Nour, and Jill Slay. "UNSW-NB15: a comprehensive data set for network intrusion detection 
systems (UNSW-NB15 network data set)."Military Communications and Information Systems Conference 
(MilCIS), 2015. IEEE, 2015.

2. Moustafa, Nour, and Jill Slay. "The evaluation of Network Anomaly Detection Systems: Statistical analysis 
of the UNSW-NB15 data set and the comparison with the KDD99 data set." Information Security Journal: 
A Global Perspective (2016): 1-14.