import mne
import numpy as np
from mne.datasets import spm_sample_data
from mne.preprocessing import ICA
from mne.minimum_norm import make_inverse_operator, apply_inverse, compute_source_morph, SourceEstimate
from mne import pick_types, create_info, Epochs, RawArray
from mne.io import Raw
from mne.coreg import fit_source_to_anat
from mne.datasets import sample
from mne import read_meg_calibration, read_meg_noise_covariance
from mne.preprocessing import MaxVolReject, create_info
from mne.minimum_norm import make_forward_solution, apply_inverse, compute_source_morph
from mne import pick_types, create_info, Epochs, RawArray
from mne.datasets import spm_sample_data
from mne.preprocessing import ICA
from mne.minimum_norm import make_inverse_operator, apply_inverse, compute_source_morph
from mne import pick_types, create_info, Epochs, RawArray
from mne.io import Raw
from mne.coreg import fit_source_to_anat
from mne.datasets import sample
from mne import read_meg_calibration, read_meg_noise_covariance
from mne.preprocessing import MaxVolReject, create_info
from mne.minimum_norm import make_forward_solution, apply_inverse, compute_source_morph
from mne import pick_types, create_info, Epochs, RawArray
from mne.datasets import spm_sample_data
from mne.preprocessing import ICA
from mne.minimum_norm import make_inverse_operator, apply_inverse, compute_source_morph
from mne import pick_types, create_info, Epochs, RawArray
from mne.io import Raw
from mne.coreg import fit_source_to_anat
from mne.datasets import sample
from mne import read_meg_calibration, read_meg_noise_covariance
from mne.preprocessing import MaxVolReject, create_info
from mne.minimum_norm import make_forward_solution, apply_inverse, compute_source_morph

# Download and load the SPM Faces dataset
data_path = spm_sample_data.get_data_path(download=False)
raw_fname = data_path + '/MEG/face/face_raw.fif'
events_fname = data_path + '/MEG/face/face_events.fif'
events_fname_scram = data_path + '/MEG/face/face_scrambled_events.fif'
anatomical_fname = data_path + '/subjects/face/face_anat+orig.mgh'
bem_fname = data_path + '/subjects/face/face_bem-sol.fif'
fsaverage_fname = sample.get_data_path() + '/subjects/fsaverage/fsaverage-pial.mgz'

# Load data
raw = Raw.read_raw(raw_fname, preload=True)
raw.set_montage('standard_1020', match_case=False, match_alias=True)

# Filter data
raw.filter(l_freq=1.0, h_freq=45.0)

# Create epochs for faces and scrambled
events = mne.read_events(events_fname)
events_scram = mne.read_events(events_fname_scram)

# Define event IDs (assuming 1 for faces, 2 for scrambled, adjust if needed)
event_id = {'faces': 1, 'scrambled': 2}
epochs_faces = Epochs(raw, events=events, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=None, verbose=False)
epochs_scrambled = Epochs(raw, events=events_scram, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=None, verbose=False)

# Average epochs (optional step before ICA if needed, but usually ICA is on raw or long epochs)
# Here we proceed with ICA on the raw data for better artifact removal
ica = ICA(n_components=0.99, method='fast', random_state=9773, max_iter='auto')
ica.fit(raw)

# Find and remove major artifacts
ica.plot_components(pick_types=eeg=True)  # Note: SPM MEG doesn't have EEG, so this might skip or show MEG components
# Assuming MEG artifacts are in the first few components or identified by variance
ica.exclude = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # Example: remove first 10 components
raw_clean = ica.apply(raw, pick_types=meg=True)

# Re-create epochs from cleaned data
epochs_faces_clean = Epochs(raw_clean, events=events, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=None, verbose=False)
epochs_scrambled_clean = Epochs(raw_clean, events=events_scram, event_id=event_id, tmin=-0.2, tmax=0.8, baseline=None, verbose=False)

# Compute contrast epochs (faces - scrambled)
epochs_contrast = epochs_faces_clean - epochs_scrambled_clean

# Estimate noise covariance
noise_cov = epochs_contrast.get_data_covariance()

# Compute forward model
fwd = make_forward_solution(raw_clean, meg=True, eeg=False, subject='fsaverage', verbose=False)

# Compute inverse operator using dSPM
inverse_operator = make_inverse_operator(fwd, noise_cov, 'dSPM', loose=0.2, depth=1.0)

# Apply inverse solution to the contrast epochs
stc = apply_inverse(epochs_contrast, inverse_operator, lambda2=1.0, method='dSPM', verbose=False)

# Compute source morph to fsaverage for visualization
morph = compute_source_morph(stc, subject_from='fsaverage', subject_to='fsaverage', verbose=False)

# Plot the contrast in 3D
morph.plot_stc(stc, hemi='both', time_viewer=True, show=False)
morph.plot_stc(stc, hemi='both', time_viewer=False, show=True)

# Additional visualization: fields on MEG helmet
from mne.viz import plot_sensors
plot_sensors(raw_clean.info, show=True)

# Save or further process as needed
# stc.save('face_contrast_dspm.stc')