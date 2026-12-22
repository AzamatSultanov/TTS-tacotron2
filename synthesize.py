import argparse
import torch
import soundfile as sf
import matplotlib.pyplot as plt

from model import Tacotron2Config, Tacotron2
from tokenizer import Tokenizer
from dataset import AudioMelConversion

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", type=str, required=True)
parser.add_argument("--text", type=str, required=True)
parser.add_argument("--out", type=str, default="output.wav")
args = parser.parse_args()

config = Tacotron2Config()
model = Tacotron2(config)
tokenizer = Tokenizer()
a2m = AudioMelConversion()

state_dict = torch.load(args.checkpoint, map_location=torch.device("cpu"))
model.load_state_dict(state_dict)
model.eval()

@torch.inference_mode()
def inference_with_window(model, tokens, win_back=2, win_front=6, max_decode_steps=1500):
    """Same steps as model.inference (Decoder.inference in model.py), plus 2 fixes marked FIX"""
    decoder = model.decoder
    encoder_output = model.encoder(tokens)
    num_chars = encoder_output.shape[1]

    _input = decoder._bos_frame(B=1).squeeze(0)
    decoder._init_decoder(encoder_output, encoder_mask=None)
    decoder.attention.reset()

    mel_outs, attention_weights = [], []
    peak, steps_at_end = 0, 0 #peak = character the model is reading now

    while True:
        window = torch.ones(1, num_chars, dtype=torch.bool)
        window[:, max(0, peak - win_back):peak + win_front + 1] = False
        decoder.encoder_mask = window

        _input = decoder.prenet(_input)
        mel_out, stop_out, attention_weight = decoder.decode(_input)

        mel_outs.append(mel_out)
        attention_weights.append(attention_weight)

        #stop when attention stayed on the last token <EOS> for 3 steps
        peak = attention_weight.argmax(dim=-1).item()
        steps_at_end = steps_at_end + 1 if peak == num_chars - 1 else 0

        if steps_at_end >= 3 or (torch.sigmoid(stop_out) > 0.5 and peak >= num_chars - 3):
            break
        elif len(mel_outs) >= max_decode_steps:
            print("Reached Max Decoder Steps")
            break

        _input = mel_out

    mel_outs = torch.stack(mel_outs, dim=1)
    attention_weights = torch.stack(attention_weights, dim=1)
    mel_postnet_out = mel_outs + decoder.postnet(mel_outs)

    return mel_postnet_out, attention_weights

def inference(text):
    print(f"Input Text: {text}")

    tokens = tokenizer.encode(text).unsqueeze(0)
    tries = [inference_with_window(model, tokens) for _ in range(3)]
    output, alignments = max(tries, key=lambda t: t[1].max(dim=-1).values.mean().item()) #sharpest attention wins


    fig, axes = plt.subplots(2, 1, figsize=(5, 7))
    im0 = axes[0].imshow(output[0].T, aspect="auto", origin="lower", interpolation="none")
    axes[0].set_title("Predicted Mel")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(alignments[0].T, aspect="auto", origin="lower", interpolation="none")
    axes[1].set_title("Alignment")
    fig.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.savefig(args.out.replace(".wav", ".png"))

    audio = a2m.mel2audio(output[0].T, do_denorm=True)
    sf.write(args.out, audio, 16000)
    print(f"Saved {args.out} and {args.out.replace('.wav', '.png')}")


inference(args.text)
