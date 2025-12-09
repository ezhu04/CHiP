# CHiP: CHinese in Pinyin

This repository contains code, model, dataset for CHiP, with contributions from ChineseBERT.

**[ChineseBERT: Chinese Pretraining Enhanced by Glyph and Pinyin Information](https://arxiv.org/pdf/2106.16038.pdf)**  
*Zijun Sun, Xiaoya Li, Xiaofei Sun, Yuxian Meng, Xiang Ao, Qing He, Fei Wu and Jiwei Li*


## Download 
The pre-trained ChineseBERT models in Pytorch version and followed huggingFace model format. 

* **`ChineseBERT-base`**：12-layer, 768-hidden, 12-heads, 147M parameters 
* **`ChineseBERT-large`**: 24-layer, 1024-hidden, 16-heads, 374M parameters   
  
It can be downloaded here:

| Model | Model Hub | Google Drive |
| --- | --- | --- |
| **`ChineseBERT-base`**  | [564M](https://huggingface.co/ShannonAI/ChineseBERT-base) | [560M](https://drive.google.com/file/d/1CseJzc58W4s8U_eIuAnshHQmnmi7Sr5-/view?usp=sharing) |
| **`ChineseBERT-large`**   | [1.4G](https://huggingface.co/ShannonAI/ChineseBERT-large) | [1.4G](https://drive.google.com/file/d/1-glLDbmCrPgs_odjPvacaBniY0KnC8Z5/view?usp=sharing) |


*Note: The model hub contains model, fonts and pinyin config files.*

## Experiments

## ChnSentiCorp
ChnSentiCorp is a dataset for sentiment analysis.  
Evaluation Metrics: Accuracy

| Model  | Test |  
|  ----  | ----  |
| BPE Pinyin (Tonal) | 68.19 ± 0.43 | 
| Hardcoded Pinyin (Tonal) | 60.25 ± 0.72 | 
| BPE Pinyin (Non-tonal) | 81.58 ± 0.95 | 
| Hardcoded Pinyin (Non-tonal) | 82.47 ± 2.13 | 
| ChineseBERT | 95.47 ± 1.38 | 

Training details and code can be find [HERE](tasks/ChnSetiCorp/README.md)

### CMRC

CMRC is a machine reading comprehension task dataset.  
Evaluation Metrics: F1 and EM

| Model  | Test F1 | Test EM |  
|  ----  | ----  | ----  |
| BPE Pinyin (Tonal) | 1.07 ± 0.31 | 0.93 ± 0.38 | 
| Hardcoded Pinyin (Tonal) | 0.37 ± 0.58 | 0.30 ± 0.43 | 
| BPE Pinyin (Non-tonal) | 0.15 ± 0.17 | 0.00 ± 0.00 | 
| Hardcoded Pinyin (Non-tonal) | 0.52 ± 0.32 | 0.37 ± 0.38 | 
| ChineseBERT | 32.08 ± 6.41 | 14.03 ± 6.37 | 

Training details and code can be find [HERE](tasks/CMRC/README.md)
