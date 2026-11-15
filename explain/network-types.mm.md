# Neural Network အမျိုးအစားများ

Neural network အမျိုးအစား **အရေအတွက် ပုံသေ မရှိ** — အသစ်များ ဆက်လက် ပေါ်နေသည်။ လက်တွေ့တွင် အဓိက **မိသားစုကြီးများ** ကို ဦးစွာ သိရန် လုံလောက်သည်။

## 1. Feedforward / MLP (Multi-Layer Perceptron)

- Layer: fully connected (`Linear`) များ
- Data flow: input → hidden → output (loop မရှိ)
- သင့်တော်: ဇယားဒေတာ၊ vector ရိုးရိုး
- အားနည်း: ပုံ/စာကို မပြင်ဘဲ တိုက်ရိုက် သုံးလျှင်
- **ဤပရောဂျက် (အဟောင်း):** ပုံ flatten → MLP

## 2. CNN (Convolutional Neural Network)

- Layer: convolution, pooling, ထို့နောက် classifier ငယ်
- အယူအဆ: ဒေသခံ filter + weight မျှဝေ (2D/3D grid)
- သင့်တော်: ပုံ၊ လက်ရေး၊ vision
- **ဤပရောဂျက် (လက်ရှိ):** `1×64×64` စာလုံးပုံ → CNN → class 62

## 3. RNN (Recurrent Neural Network)

- Layer: အချိန်အဆင့်အလိုက် ပြောင်းသော hidden state
- အယူအဆ: ယခင်အဆင့်များကို မှတ်သား (sequence)
- သင့်တော်: sequence တို၊ NLP/speech ဟောင်းများ
- မျိုးကွဲ: vanilla RNN၊ **LSTM**၊ **GRU** (ရေရှည် memory ပိုကောင်း)

## 4. Transformer / Attention networks

- Layer: self-attention + feedforward block
- အယူအဆ: token တိုင်း အခြား token များကို ကြည့်နိုင်
- သင့်တော်: ဘာသာစကား၊ vision (ViT)၊ multimodal
- ခေတ်သစ် LLM (GPT ပုံစံ) ၏ အခြေခံ

## 5. Autoencoder / Encoder–Decoder

- ဖွဲ့စည်းပုံ: input ချုံ့ → latent code → ပြန်တည်ဆောက်/decode
- သင့်တော်: compression, denoising, anomaly detection
- ဆက်စပ်: VAE (variational autoencoder)

## 6. Generative models (ဥပမာများ)

တစ်ခုတည်းသော architecture မဟုတ် — နမူနာအသစ် ထုတ်ရန် ရည်ရွယ်ချက်:

| အမျိုးအစား | အယူအဆ |
|-----------|--------|
| **GAN** | Generator vs discriminator |
| **Diffusion** | အဆင့်ဆင့် denoising ဖြင့် ပုံ/အသံ ထုတ် |
| **Autoregressive** | နောက် token/pixel ခန့်မှန်း (မကြာခဏ Transformer) |

## 7. Graph Neural Network (GNN)

- Input: node + edge (graph)
- သင့်တော်: မော်လီကျူး၊ လူမှုကွန်ရက်၊ knowledge graph

## 8. Hybrid / အထူးပြု net များ

စနစ်များစွာက မိသားစုများ ရောသုံးသည်၊ ဥပမာ:

- CNN + RNN (ဗီဒီယို)
- CNN + Transformer (vision–language)
- CNN/Transformer feature ပေါ်တွင် MLP ခေါင်း

## ဤလက်ရေးပရောဂျက်နှင့် ချိတ်ဆက်ချက်

| လိုအပ်ချက် | ရွေးလေ့ရှိသည် |
|-----------|----------------|
| စာလုံးပုံ တစ်ပုံခွဲခြား | **CNN** (ယခုသုံး) |
| Pixel flatten + dense layer | **MLP** (အစမ်း; ဤနေရာတွင် အားနည်း) |
| စာကြောင်း တစ်ကြောင်းလုံး sequence | CNN/Transformer feature + sequence model |
| လက်ရေးပုံ အသစ် ထုတ် | GAN / Diffusion (အလုပ်မတူ) |

**နိဂုံး:** အရေအတွက် ပိတ်မရေတွက်ဘဲ **မိသားစု** (MLP, CNN, RNN/LSTM, Transformer, …) အလိုက် တွေးပါ။ ဤ စာလုံးပုံ dataset အတွက် **CNN** က အသင့်တော်ဆုံး ဖြစ်သည်။

---

#
