# Install environment & Libraries
### On Linux
```bach
python3 -m venv venv
source venv/bin/activate
```

### On Windows

```bach
python -m venv venv
venv\Scripts\activate
```

```bach
pip install tensorflow scikit-learn numpy
```

---
---


# Run the code  

```bach
python main.py
```

---
---

# Output

```bach

(venv) montagab@Sniper:~/spamClassifier$ python main.py 
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780174339.420994    1565 cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
I0000 00:00:1780174339.692810    1565 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1780174342.470800    1565 cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
[+] Loading and preparing data...
X_train.shape: (4180, 100)
X_test.shape: (1394, 100)
y_train.shape: (4180, 2)
y_test.shape: (1394, 2)
[+] Building model...
/home/montagab/spamClassifier/venv/lib/python3.12/site-packages/keras/src/layers/core/embedding.py:103: UserWarning: Argument `input_length` is deprecated. Just remove it.
  warnings.warn(
E0000 00:00:1780174344.955728    1565 cuda_platform.cc:52] failed call to cuInit: INTERNAL: CUDA error: Failed call to cuInit: UNKNOWN ERROR (303)
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ embedding (Embedding)                │ ?                           │     0 (unbuilt) │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ lstm (LSTM)                          │ ?                           │     0 (unbuilt) │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dropout (Dropout)                    │ ?                           │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense (Dense)                        │ ?                           │     0 (unbuilt) │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 0 (0.00 B)
 Trainable params: 0 (0.00 B)
 Non-trainable params: 0 (0.00 B)
[+] Training model...
Epoch 1/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 16s 203ms/step - accuracy: 0.9304 - loss: 0.2063 - val_accuracy: 0.9785 - val_loss: 0.0736
Epoch 2/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 13s 201ms/step - accuracy: 0.9897 - loss: 0.0372 - val_accuracy: 0.9835 - val_loss: 0.0511
Epoch 3/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 16s 237ms/step - accuracy: 0.9959 - loss: 0.0151 - val_accuracy: 0.9835 - val_loss: 0.0504
Epoch 4/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 12s 183ms/step - accuracy: 0.9978 - loss: 0.0092 - val_accuracy: 0.9828 - val_loss: 0.0525
Epoch 5/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 21s 185ms/step - accuracy: 0.9993 - loss: 0.0035 - val_accuracy: 0.9842 - val_loss: 0.0591
Epoch 6/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 13s 197ms/step - accuracy: 0.9995 - loss: 0.0012 - val_accuracy: 0.9857 - val_loss: 0.0935
Epoch 7/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 12s 184ms/step - accuracy: 0.9995 - loss: 0.0012 - val_accuracy: 0.9842 - val_loss: 0.0806
Epoch 8/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 11s 166ms/step - accuracy: 1.0000 - loss: 3.2862e-04 - val_accuracy: 0.9828 - val_loss: 0.0834
Epoch 9/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 11s 166ms/step - accuracy: 1.0000 - loss: 1.7472e-04 - val_accuracy: 0.9842 - val_loss: 0.0882
Epoch 10/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 11s 163ms/step - accuracy: 1.0000 - loss: 9.6010e-05 - val_accuracy: 0.9849 - val_loss: 0.0907
Epoch 11/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 11s 163ms/step - accuracy: 1.0000 - loss: 8.6171e-05 - val_accuracy: 0.9857 - val_loss: 0.0924
Epoch 12/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 14s 210ms/step - accuracy: 1.0000 - loss: 5.8673e-05 - val_accuracy: 0.9864 - val_loss: 0.0881
Epoch 13/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 12s 184ms/step - accuracy: 1.0000 - loss: 4.0510e-05 - val_accuracy: 0.9878 - val_loss: 0.0888
Epoch 14/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 25s 254ms/step - accuracy: 1.0000 - loss: 5.6688e-05 - val_accuracy: 0.9857 - val_loss: 0.0949
Epoch 15/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 24s 342ms/step - accuracy: 1.0000 - loss: 3.3177e-05 - val_accuracy: 0.9885 - val_loss: 0.0921
Epoch 16/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 20s 305ms/step - accuracy: 1.0000 - loss: 2.6622e-05 - val_accuracy: 0.9885 - val_loss: 0.0931
Epoch 17/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 31s 479ms/step - accuracy: 1.0000 - loss: 1.8722e-05 - val_accuracy: 0.9871 - val_loss: 0.0916
Epoch 18/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 28s 423ms/step - accuracy: 1.0000 - loss: 2.3143e-05 - val_accuracy: 0.9871 - val_loss: 0.0921
Epoch 19/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 20s 298ms/step - accuracy: 1.0000 - loss: 1.6771e-05 - val_accuracy: 0.9871 - val_loss: 0.0930
Epoch 20/20
66/66 ━━━━━━━━━━━━━━━━━━━━ 31s 478ms/step - accuracy: 1.0000 - loss: 1.3878e-05 - val_accuracy: 0.9871 - val_loss: 0.0933
[+] Evaluating model...
44/44 ━━━━━━━━━━━━━━━━━━━━ 3s 64ms/step - accuracy: 0.9871 - loss: 0.0933
Loss: 0.09325315058231354
Accuracy: 98.71%

[+] Testing predictions:
Message 1: Congratulations! You have won 100,000 dollars this week, click here to claim fast
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 347ms/step
Prediction: spam

Message 2: Hello everyone my name is moayad and I am a master student, can you do me a favor?
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 82ms/step
Prediction: ham

```


![Training Result](image/training-result.jpg)