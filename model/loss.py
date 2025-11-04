import torch
import torch.nn as nn
import torch.nn.functional as F

class FastSpeech2Loss(nn.Module):
    def __init__(self, preprocess_config, model_config):
        super(FastSpeech2Loss, self).__init__()
        self.pitch_feature_level = preprocess_config["preprocessing"]["pitch"]["feature"]
        self.energy_feature_level = preprocess_config["preprocessing"]["energy"]["feature"]
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        self.use_postnet = model_config.get("use_postnet", True)

    def forward(self, inputs, predictions):
        (
            mel_targets,
            _,
            _,
            pitch_targets,
            energy_targets,
            duration_targets,
        ) = inputs[6:]

        # --- ADD .float() CASTING HERE ---
        mel_targets = mel_targets.float()
        pitch_targets = pitch_targets.float()
        energy_targets = energy_targets.float()
        duration_targets = duration_targets.float() # Cast duration targets too
        # --- END CASTING ---


        (
            mel_predictions,
            postnet_mel_predictions,
            pitch_predictions,
            energy_predictions,
            log_duration_predictions,
            _,
            src_masks,
            mel_masks,
            src_lens,
            mel_lens,
        ) = predictions

        # --- Ensure predictions are also float ---
        mel_predictions = mel_predictions.float()
        postnet_mel_predictions = postnet_mel_predictions.float()
        pitch_predictions = pitch_predictions.float()
        energy_predictions = energy_predictions.float()
        log_duration_predictions = log_duration_predictions.float()
        # --- End Prediction Casting ---


        src_masks_select = ~src_masks
        mel_masks_select = ~mel_masks

        max_mel_len = mel_predictions.shape[1]
        mel_targets = mel_targets[:, :max_mel_len, :]
        mel_masks_select = mel_masks_select[:, :max_mel_len]

        log_duration_targets = torch.log(duration_targets + 1) # Already float now

        mel_targets.requires_grad = False
        pitch_targets.requires_grad = False
        energy_targets.requires_grad = False
        log_duration_targets.requires_grad = False

        # --- The rest of the slicing/padding/loss calculation code remains the same ---
        if self.pitch_feature_level == "phoneme_level":
            seq_len_phoneme = src_masks_select.shape[1]
            if pitch_targets.shape[1] > seq_len_phoneme:
                pitch_targets = pitch_targets[:, :seq_len_phoneme]
            elif pitch_targets.shape[1] < seq_len_phoneme:
                pitch_targets = F.pad(pitch_targets, (0, seq_len_phoneme - pitch_targets.shape[1]))

            pitch_predictions_selected = pitch_predictions.masked_select(src_masks_select)
            pitch_targets_selected = pitch_targets.masked_select(src_masks_select)
            pitch_loss = self.mse_loss(pitch_predictions_selected, pitch_targets_selected)

        elif self.pitch_feature_level == "frame_level":
            if pitch_targets.shape[1] > max_mel_len:
                 pitch_targets = pitch_targets[:, :max_mel_len]
            elif pitch_targets.shape[1] < max_mel_len:
                 pitch_targets = F.pad(pitch_targets, (0, max_mel_len - pitch_targets.shape[1]))

            pitch_predictions_selected = pitch_predictions.masked_select(mel_masks_select)
            pitch_targets_selected = pitch_targets.masked_select(mel_masks_select)
            pitch_loss = self.mse_loss(pitch_predictions_selected, pitch_targets_selected)
        else:
             pitch_loss = torch.tensor(0.0, device=pitch_targets.device)

        if self.energy_feature_level == "phoneme_level":
            seq_len_phoneme = src_masks_select.shape[1]
            if energy_targets.shape[1] > seq_len_phoneme:
                energy_targets = energy_targets[:, :seq_len_phoneme]
            elif energy_targets.shape[1] < seq_len_phoneme:
                energy_targets = F.pad(energy_targets, (0, seq_len_phoneme - energy_targets.shape[1]))

            energy_predictions_selected = energy_predictions.masked_select(src_masks_select)
            energy_targets_selected = energy_targets.masked_select(src_masks_select)
            energy_loss = self.mse_loss(energy_predictions_selected, energy_targets_selected)

        elif self.energy_feature_level == "frame_level":
            if energy_targets.shape[1] > max_mel_len:
                 energy_targets = energy_targets[:, :max_mel_len]
            elif energy_targets.shape[1] < max_mel_len:
                 energy_targets = F.pad(energy_targets, (0, max_mel_len - energy_targets.shape[1]))

            energy_predictions_selected = energy_predictions.masked_select(mel_masks_select)
            energy_targets_selected = energy_targets.masked_select(mel_masks_select)
            energy_loss = self.mse_loss(energy_predictions_selected, energy_targets_selected)
        else:
            energy_loss = torch.tensor(0.0, device=energy_targets.device)

        seq_len_phoneme = src_masks_select.shape[1]
        if log_duration_targets.shape[1] > seq_len_phoneme:
            log_duration_targets = log_duration_targets[:, :seq_len_phoneme]
        elif log_duration_targets.shape[1] < seq_len_phoneme:
            log_duration_targets = F.pad(log_duration_targets, (0, seq_len_phoneme - log_duration_targets.shape[1]))

        log_duration_predictions_selected = log_duration_predictions.masked_select(src_masks_select)
        log_duration_targets_selected = log_duration_targets.masked_select(src_masks_select)
        duration_loss = self.mse_loss(log_duration_predictions_selected, log_duration_targets_selected)

        mel_predictions_selected = mel_predictions.masked_select(mel_masks_select.unsqueeze(-1))
        mel_targets_selected = mel_targets.masked_select(mel_masks_select.unsqueeze(-1))
        mel_loss = self.mae_loss(mel_predictions_selected, mel_targets_selected)

        postnet_mel_loss = torch.tensor(0.0, device=mel_targets.device)
        if self.use_postnet:
            postnet_mel_predictions_selected = postnet_mel_predictions.masked_select(
                mel_masks_select.unsqueeze(-1)
            )
            postnet_mel_loss = self.mae_loss(postnet_mel_predictions_selected, mel_targets_selected)

        total_loss = (
            mel_loss + postnet_mel_loss + duration_loss + pitch_loss + energy_loss
        )

        return (
            total_loss,
            mel_loss,
            postnet_mel_loss,
            pitch_loss,
            energy_loss,
            duration_loss,
        )