# Agent-Sentinel
A network monitoring system which detects network attacks periodically by feeding data into a machine learning agent that is trained on public network attack data from UNSW research. This simple project demonstrates my understanding of machine learning and its applications.

Training data [here](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

## Docker boot up

Ensure you have the latest version of docker installed. Docker versions can be found [here](https://www.docker.com/products/docker-desktop/)

Run:
```
docker build -t agent-sentinel .
docker run --rm -it agent-sentinel
```

## Manual run
After cloning the repo and installing python, run the following command to capture live network traffic on your device:
```
pip install torch numpy pandas scikit-learn joblib scapy
python main.py
```

## Tech stack

[Python 3.11 or newer](https://www.python.org/downloads/)

- Pytorch:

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
pip install torch numpy pandas scikit-learn joblib scapy
```

Please note, if you would like to use testcapture.py you must use your own pcap file.

**References**

1. Moustafa, Nour, and Jill Slay. "UNSW-NB15: a comprehensive data set for network intrusion detection 
systems (UNSW-NB15 network data set)."Military Communications and Information Systems Conference 
(MilCIS), 2015. IEEE, 2015.

2. Moustafa, Nour, and Jill Slay. "The evaluation of Network Anomaly Detection Systems: Statistical analysis 
of the UNSW-NB15 data set and the comparison with the KDD99 data set." Information Security Journal: 
A Global Perspective (2016): 1-14.