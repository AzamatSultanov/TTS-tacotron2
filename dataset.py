import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import librosa
import numpy as np
from tokenizer import Tokenizer
import soundfile as sf
import math

#helper functions
def load_wav(path_to_audio, sr=16000):
    audio, orig_sr = sf.read(path_to_audio, dtype="float32")

    if sr != orig_sr: #if sample rate is different => resample (librosa, so the GPU machine doesn't need torchaudio)
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr).astype(np.float32)

    return torch.from_numpy(audio)

def amp_to_db(x, min_db = -100):
    clip_val = 10 ** (min_db / 20)
    return 20 * torch.log10(torch.clamp(x, min=clip_val))

def db_to_amp(x):
    return 10**(x/20)

def normalize(x, min_db = -100, max_abs_val = 4): #let's rescale everything between [-c, c] (non-nvidia implementation)
    x = (x - min_db) / -min_db
    x = 2 * max_abs_val * x - max_abs_val
    x = torch.clip(x, min=-max_abs_val, max=max_abs_val)
    return x

def denormalize(x, min_db = -100, max_abs_val = 4):
    x = torch.clip(x, min=-max_abs_val, max=max_abs_val)
    x = (x + max_abs_val) / (2 * max_abs_val)
    x = x * -min_db + min_db
    return x


#convert our data into MelSpectograms
class AudioMelConversion():
    def __init__(self, num_mels = 80, sampling_rate = 16000, n_fft = 1024, window_size = 1024, hop_size = 256, #80 bins each representing 1024 time stepsf
                 fmin = 0, fmax = 8000, center = False, min_db = -100, max_scaled_abs = 4): 

        self.num_mels = num_mels
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.window_size = window_size
        self.hop_size = hop_size
        self.fmin = fmin
        self.fmax = fmax
        self.center = center
        self.min_db = min_db
        self.max_scaled_abs = max_scaled_abs

        self.spec2mel = self._get_spec2mel_proj()
        self.mel2spec = torch.linalg.pinv(self.spec2mel)

    def _get_spec2mel_proj(self):
        mel = librosa.filters.mel(sr=self.sampling_rate, n_fft=self.n_fft, n_mels=self.num_mels, fmin=self.fmin, fmax=self.fmax)
        #it is a 80x513 matrix that turns a normal spectrogram into a mel spectrogram. 80 = bins, 513 = n_fft // 2 + 1
        
        #It is not invertable (not square)!!! But we can use pseudo inverse
        return torch.from_numpy(mel)

    def audio2mel(self, audio, do_norm = False):
        if not isinstance(audio, torch.Tensor):
            audio = torch.tensor(audio, dtype=torch.float32)

        spectogram = torch.stft(input=audio, 
                                 n_fft=self.n_fft, 
                                 hop_length=self.hop_size, 
                                 win_length=self.window_size, 
                                 window=torch.hann_window(self.window_size).to(audio.device), 
                                 center=self.center, 
                                 pad_mode="reflect", 
                                 normalized=False, 
                                 onesided=True,
                                 return_complex=True)

        spectogram = torch.abs(spectogram)
        mel = torch.matmul(self.spec2mel.to(spectogram.device), spectogram) # our melspectogram
        mel = amp_to_db(mel, self.min_db) #transformed version

        if do_norm:
            mel = normalize(mel, self.min_db, self.max_scaled_abs) #scaling

        return mel

    def mel2audio(self, mel, do_denorm=False, griffin_lim_iter=50):
        if do_denorm:
            mel = denormalize(mel, self.min_db, self.max_scaled_abs)

        mel = db_to_amp(mel)

        #applying griffin lim alg to get the audio back from the mel only. Usually we would need both spectogram and PHASE
        spectogram = torch.matmul(self.mel2spec.to(mel.device), mel).cpu().numpy()
        audio = librosa.griffinlim(S=spectogram, n_iter=griffin_lim_iter, hop_length=self.hop_size, 
                                   win_length=self.window_size, n_fft=self.n_fft, window="hann") 

        #transform it to its usual form
        audio *= 32767 / max(0.01, np.max(np.abs(audio)))
        audio = audio.astype(np.int16)

        return audio

    def mel2audio_hifigan(self, mel, do_denorm=False):
        from speechbrain.inference.vocoders import HIFIGAN

        if not hasattr(self, "hifi_gan"): #loading the vocoder only once
            self.hifi_gan = HIFIGAN.from_hparams(source="speechbrain/tts-hifigan-libritts-16kHz",
                                                 savedir="pretrained_models/hifigan_16k")
        if do_denorm:
            mel = denormalize(mel, self.min_db, self.max_scaled_abs)

        log_mel = mel * math.log(10) / 20
        with torch.no_grad():
            audio = self.hifi_gan.decode_batch(log_mel.unsqueeze(0))
        return audio.squeeze().cpu().numpy()


class TTSDataset(Dataset):
    def __init__(self, 
                 path_to_metadata,
                 sample_rate=16000,
                 n_fft=1024, 
                 window_size=1024, 
                 hop_size=256, 
                 fmin=0,
                 fmax=8000, 
                 num_mels=80, 
                 center=False, 
                 normalized=False, 
                 min_db=-100, 
                 max_scaled_abs=4):
        
        self.metadata = pd.read_csv(path_to_metadata)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_size = window_size
        self.hop_size = hop_size
        self.fmin = fmin
        self.fmax = fmax 
        self.num_mels = num_mels
        self.center = center
        self.normalized = normalized
        self.min_db = min_db
        self.max_scaled_abs = max_scaled_abs

        self.transcript_lengths = [len(Tokenizer().encode(t)) for t in self.metadata["normalized_transcript"]]
   
        self.audio_proc = AudioMelConversion(num_mels=self.num_mels, 
                                                 sampling_rate=self.sample_rate, 
                                                 n_fft=self.n_fft, 
                                                 window_size=self.win_size, 
                                                 hop_size=self.hop_size, 
                                                 fmin=self.fmin, 
                                                 fmax=self.fmax, 
                                                 center=self.center,
                                                 min_db=self.min_db, 
                                                 max_scaled_abs=self.max_scaled_abs)

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        sample = self.metadata.iloc[idx]
        
        path_to_audio = sample["file_path"]
        transcript = sample["normalized_transcript"]

        audio = load_wav(path_to_audio, sr=self.sample_rate)

        #cut the silence before the first and after the last word (found in data_prep.py)
        if "trim_start" in sample:
            audio = audio[int(sample["trim_start"] * self.sample_rate):int(sample["trim_end"] * self.sample_rate)]

        mel = self.audio_proc.audio2mel(audio, do_norm=True)

        return transcript, mel.squeeze(0) #pair (text, mel) - or (input, target)

def build_padding_mask(lengths):
    """True/False grid with one row per exampl. Marks which positions are padding."""
    B = lengths.size(0)
    T = torch.max(lengths).item()

    mask = torch.zeros(B, T)
    for i in range(B):
        mask[i, lengths[i]:] = 1

    return mask.bool()

def TTSCollator():
    """turns several examples into one batch"""
    tokenizer = Tokenizer()

    def _collate_fn(batch):
        texts = [tokenizer.encode(b[0]) for b in batch]
        mels = [b[1] for b in batch]
        
        ### Get Lengths of Texts and Mels ###
        input_lengths = torch.tensor([t.shape[0] for t in texts], dtype=torch.long)
        output_lengths = torch.tensor([m.shape[1] for m in mels], dtype=torch.long)

        ### Sort by Text Length (as we will be using packed tensors later) ###
        input_lengths, sorted_idx = input_lengths.sort(descending=True)
        texts = [texts[i] for i in sorted_idx]
        mels = [mels[i] for i in sorted_idx]
        output_lengths = output_lengths[sorted_idx]

        #pad text
        text_padded = torch.nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=tokenizer.pad_token_id)

        #pad mel
        max_target_len = max(output_lengths).item()
        num_mels = mels[0].shape[0]
        
        #get gate which tells when to stop decoding. 0 is keep decoding, 1 is stop
        mel_padded = torch.zeros((len(mels), num_mels, max_target_len))
        gate_padded = torch.zeros((len(mels), max_target_len))

        for i, mel in enumerate(mels):
            t = mel.shape[1]
            mel_padded[i, :, :t] = mel
            gate_padded[i, t-1:] = 1
        
        mel_padded = mel_padded.transpose(1,2)

        return text_padded, input_lengths, mel_padded, gate_padded, build_padding_mask(input_lengths), build_padding_mask(output_lengths)


    return _collate_fn

#similar data (by len) => batch. Then shuffle the batch order (so the learning is not skewed)
#for efficiency
class BatchSampler:
    def __init__(self, dataset, batch_size, drop_last=False):
        self.sampler = torch.utils.data.SequentialSampler(dataset) #since our data is already sorted, it will grab a similar data (in len)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.batches = self._make_batches()

    def _make_batches(self):
        indices = [i for i in self.sampler]

        if self.drop_last:
            total_size = (len(indices) // self.batch_size) * self.batch_size
            indices = indices[:total_size]

        return [indices[i:i+self.batch_size] for i in range(0, len(indices), self.batch_size)]

    def __iter__(self): #iterator, called at the start of every epoch => new random batch order each epoch
        for i in torch.randperm(len(self.batches)):
            yield self.batches[i]

    def __len__(self):
        return len(self.batches)