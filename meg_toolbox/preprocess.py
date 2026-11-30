#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Preprocessing MEG data.

Author: Sebastian Coleman
"""

import numpy as np
import mne
from datetime import datetime
from scipy.ndimage import label
from scipy.stats import kurtosis

def is_outlier(data, threshold=3.5, only_positive=True):
    """
    Identify outliers using a median absolute deviation (MAD) criterion.
    """
    data = np.asarray(data)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    if mad == 0:
        outliers = np.zeros_like(data, dtype=bool)
    else:
        modified_z = 0.6745 * (data - median) / mad
        if only_positive==True:
            outliers = modified_z > threshold
        else:
            outliers = np.abs(modified_z) > threshold

    return outliers

def basic_preprocess(
    raw,
    grad_comp=13,
    picks="mag",
    l_freq=1.0,
    h_freq=100.0,
    notch=60.0,
    notch_width=1.0,
    resample_sfreq=250.0
):
    """
    Apply basic preprocessing steps to a Raw object.
    """
    
    print('Preprocessing...')
    raw = raw.copy()

    if grad_comp is not None:
        raw.apply_gradient_compensation(grad_comp, verbose=False)

    if picks is not None:
        raw.pick(picks, verbose=False)

    if l_freq is not None or h_freq is not None:
        raw.filter(l_freq, h_freq, verbose=False)

    if notch is not None:
        raw.notch_filter(notch, notch_widths=notch_width, verbose=False)

    if resample_sfreq is not None:
        raw.resample(resample_sfreq, verbose=False)

    print('Finished!')

    return raw

def remove_noisy_channels(
    raw, 
    f_band=(20, 100),
    z_threshold=5.0,
    drop=True,
    only_upper=True,
    ):
    """
    Detect and mark bad channels using signal variance.
    """
    
    print('Detecting bad channels...')
    raw = raw.copy()
    noise, _ = mne.time_frequency.psd_array_welch(raw.get_data(reject_by_annotation='omit'),
                                               raw.info['sfreq'], 
                                               fmin=f_band[0], fmax=f_band[1],
                                               n_fft=int(2*raw.info['sfreq']),
                                               verbose=False)
    variances = np.mean(10*np.log10(noise), 1)
    outliers = is_outlier(variances, z_threshold, only_positive=only_upper)
    bad_chans = [raw.ch_names[i] for i in range(len(raw.ch_names)) if outliers[i]]
    raw.info['bads'] += bad_chans
    raw.info['bads'] = [str(inst) for inst in raw.info['bads']]
    
    if drop==True:
        raw.drop_channels(raw.info['bads'])
    
    print('Finished!')
    print(f'Removed {len(bad_chans)} channels')
    
    return raw

def remove_kurtotic_channels(raw, f_band=(1,45), max_k=50, drop=True):
    
    """
    Remove noisy channels based on kurtosis.
    """
    
    print('Detecting bad channels...')
    raw = raw.copy()
    raw_filt = raw.copy().filter(f_band[0], f_band[1], verbose=False)
    k_data = kurtosis(raw_filt.get_data(), axis=-1)
    outliers = k_data > max_k
    bad_chans = [raw.ch_names[i] for i in range(len(raw.ch_names)) if outliers[i]]
    raw.info['bads'] += bad_chans
    raw.info['bads'] = [str(inst) for inst in raw.info['bads']]

    if drop==True:
        raw.drop_channels(raw.info['bads'])
    
    print('Finished!')
    print(f'Removed {len(bad_chans)} channels')
    
    return raw

def remove_dead_channels(raw, lower_lim=2e-21):
    
    """
    Remove dead channels based on lower amplitude limit.
    """
    
    print('Detecting dead channels...')
    raw = raw.copy()
    noise = raw.get_data()
    variances = np.var(noise, 1)
    outliers = variances < lower_lim
    bad_chans = [raw.ch_names[i] for i in range(len(raw.ch_names)) if outliers[i]]
    raw.info['bads'] += bad_chans
    raw.info['bads'] = [str(inst) for inst in raw.info['bads']]

    raw.drop_channels(raw.info['bads'])
    
    print('Finished!')
    print(f'Removed {len(bad_chans)} channels')
    
    return raw

def remove_noisy_channels_with_hfc(
        raw,
        order=2,
        f_band=(1, 100),
        z_threshold=5.0,
        iterations=3,
        ):
    """
    Apply HFC and remove noisy channels in one step - useful for OPM data.
    These steps are combined as it is important that bad channels are
    removed prior to HFC, but HFC is often required to "see" the bad channels.
    """
    
    print('Removing noisy channels and applying HFC...')
    raw = raw.copy()
    
    # apply HFC to temporary raw to find bad channels
    bad_chans = []
    for i in range(iterations):
        raw_temp = raw.copy()
        raw_temp.drop_channels(bad_chans)
        projs = mne.preprocessing.compute_proj_hfc(raw_temp.info, order=order)
        raw_temp.add_proj(projs).apply_proj(verbose="error")
        noise = 10*np.log10(raw_temp.compute_psd(fmin=f_band[0], fmax=f_band[1], n_fft=int(2*raw.info['sfreq']), verbose=False).get_data())
        variances = np.mean(noise, 1)
        outliers = is_outlier(variances, z_threshold)
        bad_chans += [raw_temp.ch_names[i] for i in range(len(raw_temp.ch_names)) if outliers[i]]
        print('Iter ' + str(i+1) + ': dropped ' + str(np.sum(outliers)) + ' channels')
        if np.sum(outliers)==0:
            break
    
    # remove bad channels and apply HFC
    raw.drop_channels(bad_chans)
    projs = mne.preprocessing.compute_proj_hfc(raw.info, order=1, verbose=False)
    raw.add_proj(projs).apply_proj(verbose="error")
    print('Finished!')
    
    return raw

def recursive_hfc_preprocessing(
        raw,
        hfc_order=1,
        channel_fband=(1,100),
        segment_fband=(1,100),
        channel_z_thresh=5,
        segment_z_thresh=5,
        iterations=3,
        ):
    
    raw = raw.copy()
    
    # recursive processing
    bad_chans = []
    for i in range(iterations):
        
        # drop bad channels and apply HFC
        raw_temp = raw.copy()
        raw_temp.drop_channels(bad_chans)
        projs = mne.preprocessing.compute_proj_hfc(raw_temp.info, order=hfc_order)
        raw_temp.add_proj(projs).apply_proj(verbose="error")
        
        # find bad segments
        raw_temp = annotate_bad_segments(raw_temp, f_band=segment_fband, z_threshold=segment_z_thresh)
        
        # find bad channels
        noise, _ = mne.time_frequency.psd_array_welch(raw_temp.get_data(reject_by_annotation='omit'),
                                                   raw_temp.info['sfreq'], 
                                                   fmin=channel_fband[0], fmax=channel_fband[1],
                                                   n_fft=int(2*raw.info['sfreq']),
                                                   verbose=False)
        variances = np.mean(noise, 1)
        outliers = is_outlier(variances, channel_z_thresh)
        bad_chans += [raw_temp.ch_names[i] for i in range(len(raw_temp.ch_names)) if outliers[i]]
        print('Iter ' + str(i+1) + ': dropped ' + str(np.sum(outliers)) + ' channels')
        if np.sum(outliers)==0:
            break
    
    # remove bad channels and apply HFC
    raw.drop_channels(bad_chans)
    projs = mne.preprocessing.compute_proj_hfc(raw.info, order=1, verbose=False)
    raw.add_proj(projs).apply_proj(verbose="error")
    raw = annotate_bad_segments(raw, f_band=segment_fband, z_threshold=segment_z_thresh)
    print('Finished!')
    
    return raw


def remove_noisy_channels_with_ssp(
        raw,
        n_comps=3,
        f_band=(1,100),
        z_threshold=5.0,
        iterations=3,
        ):
    
    """
    Apply SSP and remove noisy channels in one step - useful for OPM data.
    These steps are combined as it is important that bad channels are
    removed prior to SSP, but SSP is often required to "see" the bad channels.
    """
    
    raw = raw.copy()
    
    # apply ssp to temporary raw to find bad channels
    bad_chans = []
    for i in range(iterations):
        raw_temp = raw.copy()
        raw_temp.drop_channels(bad_chans)
        projs = mne.compute_proj_raw(raw_temp, n_mag=n_comps)
        raw_temp.add_proj(projs).apply_proj()
        noise = raw_temp.copy().filter(*f_band, verbose=False).get_data(reject_by_annotation='omit')
        variances = np.var(noise, 1)
        outliers = is_outlier(variances, z_threshold)
        bad_chans += [raw_temp.ch_names[i] for i in range(len(raw_temp.ch_names)) if outliers[i]]
        print('Iter ' + str(i+1) + ': dropped ' + str(np.sum(outliers)) + ' channels')
        if np.sum(outliers)==0:
            break
    
    # remove bad channels and apply SSP
    raw.drop_channels(bad_chans)
    projs = mne.compute_proj_raw(raw, n_mag=n_comps)
    raw.add_proj(projs).apply_proj()
    print('Finished!')
    
    return raw
    
def annotate_bad_segments(
    raw,
    f_band=(20, 100),
    segment_length=0.5,
    step=0.25,
    z_threshold=5.0,
    description="BAD_segment"
    ):
    """
    Detect and annotate noisy segments using mean signal variance.
    """
    
    print('Detecting bad segments...')
    raw = raw.copy()

    sfreq = raw.info["sfreq"]
    seg_len = int(segment_length * sfreq)
    step_len = int(step * sfreq)
    noise = raw.copy().filter(*f_band, verbose=False, picks='all').get_data()

    variances = [
        np.mean(np.var(noise[:, i:i + seg_len], axis=1))
        for i in range(0, noise.shape[1], step_len)
    ]
    variances = np.asarray(variances)
    outliers = is_outlier(variances, z_threshold)

    annotations = raw.annotations
    times = raw.times + raw.first_time

    for idx, start in enumerate(range(0, noise.shape[1], step_len)):
        if outliers[idx]:
            onset = times[start]
            duration = segment_length
            annotations += mne.Annotations(
                onset=onset,
                duration=duration,
                description=description,
                orig_time=annotations.orig_time,
            )

    raw.set_annotations(annotations, verbose=False)

    print('Finished!')

    return raw

def annotate_high_amplitude_segments(
    raw,
    f_band=(20, 100),
    segment_length=0.5,
    step=0.25,
    threshold=1e-12,
    description="BAD_segment"
    ):
    """
    Detect and annotate noisy segments using maximum amplitude.
    """
    
    print('Detecting bad segments...')
    raw = raw.copy()

    sfreq = raw.info["sfreq"]
    seg_len = int(segment_length * sfreq)
    step_len = int(step * sfreq)
    noise = raw.get_data()

    amplitudes = [
        np.max(np.abs(noise[:, i:i + seg_len]))
        for i in range(0, noise.shape[1], step_len)
    ]
    amplitudes = np.asarray(amplitudes)
    outliers = amplitudes > threshold

    annotations = raw.annotations
    times = raw.times

    for idx, start in enumerate(range(0, noise.shape[1], step_len)):
        if outliers[idx]:
            onset = times[start]
            duration = segment_length
            annotations += mne.Annotations(
                onset=onset,
                duration=duration,
                description=description,
                orig_time=annotations.orig_time,
            )

    raw.set_annotations(annotations, verbose=False)

    print('Finished!')

    return raw

def annotate_high_head_movement_ctf(raw, max_mov_mm=3):
    
    raw = raw.copy()
    
    # get head position coil data
    chpi_locs = mne.chpi.extract_chpi_locs_ctf(raw)
    head_pos = mne.chpi.compute_head_pos(raw.info, chpi_locs, verbose=False)
    head_xyz = head_pos[:,1:4]*100 - head_pos[0,1:4]*100  
    head_disp = np.linalg.norm(head_xyz, axis=1)
    times = head_pos[:,0]
    
    # identify times with high movement
    threshold = max_mov_mm 
    bad_mask = head_disp > max_mov_mm
    bad_labels, _ = label(bad_mask)
    bad_times = []
    for cluster in np.unique(bad_labels[bad_labels>0]):
        cluster_times = times[bad_labels==cluster]
        time0, time1 = cluster_times[0]-1, cluster_times[-1]+1
        bad_times.append([time0, time1])
        
    # annotate
    annot = raw.annotations
    for bad_time in bad_times:
        onset = bad_time[0]
        duration = bad_time[1] - bad_time[0]
        description = 'BAD_movement'
        annot += mne.Annotations(onset, duration, description, orig_time=annot.orig_time)
    raw.set_annotations(annot, verbose=False)
    
    return raw, head_disp


def fit_ica_manual(raw, n_components=20, random_state=42, method="fastica"):
    """
    Fit ICA decomposition fully manually. User selects artefactual components interactively.

    """
    
    print('Fitting ICA...')
    raw = raw.copy()
    
    # Fit ICA
    ica = mne.preprocessing.ICA(
        n_components=n_components,
        random_state=random_state,
        method=method
    )
    ica.fit(raw, verbose=False)

    # Show interactive plots, pausing until closed
    print("Inspect ICA components. Close the figures when done.")
    ica.plot_components(nrows=int(np.floor(np.sqrt(n_components))), ncols='auto')
    ica.plot_sources(raw, block=True)

    # Apply ICA
    ica.apply(raw)

    return raw, ica
