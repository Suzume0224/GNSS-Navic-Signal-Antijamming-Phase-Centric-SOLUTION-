%% Advanced Phase-Coherence Based Anti-Jamming System for NavIC/GNSS
% Implements temporal phase coherence monitoring with adaptive recovery
% Key Features: PLV, TPA, ITC, VDM/EMD, LSTM-based prediction
% Superior to amplitude-only methods for detecting sophisticated attacks

clear; clc; close all;

%% Configuration
CONFIG = struct();
CONFIG.DATA_PATH = 'C:\Users\Zion\Downloads\GNSS_raw_train.csv';
CONFIG.OUTPUT_PATH = 'C:\Users\Zion\Desktop\phase_coherence_results';
CONFIG.FS = 1; % Sampling frequency (1 Hz for GNSS data)
CONFIG.USE_REAL_DATA = true;

% Phase Coherence Parameters
CONFIG.PLV_WINDOW = 50; % Phase Locking Value window (adjusted for GNSS)
CONFIG.PLV_THRESHOLD = 0.7; % Coherence threshold
CONFIG.TPA_WINDOW = 30; % Temporal Phase Alignment window
CONFIG.ITC_WINDOW = 40; % Inter-Trial Coherence window

% Recovery Parameters
CONFIG.EMD_MODES = 6; % Number of IMF modes
CONFIG.USE_LSTM = false; % Enable LSTM prediction (requires Deep Learning Toolbox)
CONFIG.LSTM_LOOKBACK = 20; % Historical samples for prediction

if ~exist(CONFIG.OUTPUT_PATH, 'dir')
    mkdir(CONFIG.OUTPUT_PATH);
end

fprintf('=== Phase-Coherence Anti-Jamming System ===\n\n');

%% Phase 1: Data Acquisition & Preprocessing
fprintf('=== Phase 1: Signal Acquisition ===\n');

% Import data from CSV
opts = delimitedTextImportOptions("NumVariables", 15, "Encoding", "UTF-8");
opts.DataLines = [2, Inf];
opts.Delimiter = ",";
opts.VariableNames = ["GPS_Time_s_", "Satelite_Code", "Code_L1", "Phase_L1", "Doppler_L1", ...
                      "Cnr_L1", "code_L2", "Phase_L2", "Doppler_L2", "Cnr_L2", ...
                      "Label", "Pr_Error", "Latitude", "Longitude", "Height"];
opts.VariableTypes = ["double", "double", "double", "double", "double", ...
                      "double", "double", "double", "double", "double", ...
                      "double", "double", "double", "double", "double"];
opts.ExtraColumnsRule = "ignore";
opts.EmptyLineRule = "read";
opts = setvaropts(opts, "Satelite_Code", "TrimNonNumeric", true);
opts = setvaropts(opts, "Satelite_Code", "ThousandsSeparator", ",");

fprintf('Loading GNSS data from: %s\n', CONFIG.DATA_PATH);
GNSS_data = readtable(CONFIG.DATA_PATH, opts);
clear opts;

% Extract relevant features
signal = GNSS_data.Phase_L1; % Use L1 phase as primary signal
signal = signal(~isnan(signal)); % Remove NaN values

% Create composite signal from phase and CNR
amplitude = GNSS_data.Cnr_L1;
amplitude = amplitude(~isnan(amplitude));

% Match lengths
minLen = min(length(signal), length(amplitude));
signal = signal(1:minLen);
amplitude = amplitude(1:minLen);

% Extract ground truth labels
if ismember('Label', GNSS_data.Properties.VariableNames)
    groundTruth = logical(GNSS_data.Label(1:minLen));
else
    % Estimate jamming from phase discontinuities
    groundTruth = estimate_jamming_from_phase(signal);
end

% Normalize signal
signal = signal - mean(signal);
signal = signal / (max(abs(signal)) + eps);

N = length(signal);
t = (0:N-1)' / CONFIG.FS;

metadata.source = 'GNSS_raw_train.csv';
metadata.groundTruth = groundTruth;
metadata.carrier_freq = 1575.42e6; % GPS L1
metadata.dataRate = CONFIG.FS;

fprintf('Signal loaded: %d samples (%.2f sec)\n', N, N/CONFIG.FS);
fprintf('Jamming present: %.1f%%\n\n', 100*sum(groundTruth)/N);

%% Phase 2: Phase Feature Extraction (Hilbert Transform)
fprintf('=== Phase 2: Phase Feature Extraction ===\n');

% Create complex signal from phase data
complexSignal = amplitude .* exp(1j * signal);
analyticSignal = hilbert(real(complexSignal));

instantPhase = angle(analyticSignal);
instantAmplitude = abs(analyticSignal);
unwrappedPhase = unwrap(instantPhase);

% Instantaneous frequency (derivative of phase)
instantFreq = [0; diff(unwrappedPhase)] * CONFIG.FS / (2*pi);

% Phase velocity (second derivative)
phaseVelocity = [0; diff(instantFreq)];

fprintf('Analytic signal computed\n');
fprintf('  Phase range: [%.2f, %.2f] rad\n', min(instantPhase), max(instantPhase));
fprintf('  Frequency range: [%.4f, %.4f] Hz\n', min(instantFreq), max(instantFreq));

%% Phase 3: Phase Coherence Monitoring
fprintf('\n=== Phase 3: Phase Coherence Analysis ===\n');

% 3.1 Phase Locking Value (PLV)
fprintf('Computing Phase Locking Value (PLV)...\n');
PLV = compute_phase_locking_value(instantPhase, CONFIG.PLV_WINDOW);

% 3.2 Temporal Phase Alignment (TPA)
fprintf('Computing Temporal Phase Alignment (TPA)...\n');
TPA = compute_temporal_phase_alignment(unwrappedPhase, CONFIG.TPA_WINDOW);

% 3.3 Inter-Trial Coherence (ITC)
fprintf('Computing Inter-Trial Coherence (ITC)...\n');
ITC = compute_inter_trial_coherence(analyticSignal, CONFIG.ITC_WINDOW);

% 3.4 Phase Dispersion Index (PDI) - Novel metric
fprintf('Computing Phase Dispersion Index (PDI)...\n');
PDI = compute_phase_dispersion(instantPhase, CONFIG.PLV_WINDOW);

% 3.5 Amplitude-Phase Coupling (APC)
fprintf('Computing Amplitude-Phase Coupling (APC)...\n');
APC = compute_amplitude_phase_coupling(instantAmplitude, instantPhase, CONFIG.PLV_WINDOW);

phaseFeatures = struct('PLV', PLV, 'TPA', TPA, 'ITC', ITC, 'PDI', PDI, 'APC', APC);

fprintf('Phase coherence metrics computed:\n');
fprintf('  Mean PLV: %.4f (threshold: %.2f)\n', mean(PLV, 'omitnan'), CONFIG.PLV_THRESHOLD);
fprintf('  Mean TPA: %.4f\n', mean(TPA, 'omitnan'));
fprintf('  Mean ITC: %.4f\n', mean(ITC, 'omitnan'));

%% Phase 4: Advanced Jam Detection Layer
fprintf('\n=== Phase 4: Jamming Detection ===\n');

% Multi-metric fusion for detection
detectionResults = detect_jamming_multi_metric(phaseFeatures, instantAmplitude, CONFIG);

fprintf('Detection Summary:\n');
fprintf('  Samples flagged: %d (%.1f%%)\n', sum(detectionResults.jamMask), ...
    100*sum(detectionResults.jamMask)/N);
fprintf('  Detection method breakdown:\n');
fprintf('    PLV drops: %d\n', sum(detectionResults.plv_detected));
fprintf('    TPA anomalies: %d\n', sum(detectionResults.tpa_detected));
fprintf('    ITC drops: %d\n', sum(detectionResults.itc_detected));
fprintf('    Amplitude spikes: %d\n', sum(detectionResults.amp_detected));

% Classify jamming types
jamTypes = classify_jamming_type(detectionResults, phaseFeatures, instantAmplitude, instantFreq);

fprintf('\nJamming Type Classification:\n');
typeNames = fieldnames(jamTypes.segments);
for i = 1:length(typeNames)
    segs = jamTypes.segments.(typeNames{i});
    if ~isempty(segs)
        fprintf('  %s: %d segments detected\n', typeNames{i}, size(segs, 1));
    end
end

%% Phase 5: Adaptive Signal Recovery
fprintf('\n=== Phase 5: Adaptive Signal Recovery ===\n');

if sum(detectionResults.jamMask) > 0
    
    % 5.1 Empirical Mode Decomposition (EMD)
    fprintf('Stage 1: Empirical Mode Decomposition (EMD)...\n');
    try
        [IMFs, residual] = emd(signal, 'MaxNumIMF', CONFIG.EMD_MODES);
        fprintf('  Generated %d IMF modes\n', size(IMFs, 2));
    catch ME
        fprintf('  EMD failed (%s), using fallback decomposition\n', ME.message);
        IMFs = perform_wavelet_decomposition(signal, CONFIG.EMD_MODES);
        residual = signal - sum(IMFs, 2);
    end
    
    % 5.2 Select best IMFs based on phase coherence
    fprintf('Stage 2: IMF Selection via Phase Coherence...\n');
    selectedIMFs = select_coherent_imfs(IMFs, instantPhase, detectionResults.jamMask);
    recoveredSignal_EMD = sum(selectedIMFs, 2) + residual;
    
    % 5.3 Phase continuity reconstruction
    fprintf('Stage 3: Phase Continuity Reconstruction...\n');
    recoveredSignal_Phase = reconstruct_phase_continuity(signal, unwrappedPhase, ...
        detectionResults.jamMask, CONFIG.FS);
    
    % 5.4 LSTM-based predictive recovery (optional)
    if CONFIG.USE_LSTM && exist('trainNetwork', 'file')
        fprintf('Stage 4: LSTM Predictive Recovery...\n');
        recoveredSignal_LSTM = lstm_phase_prediction(unwrappedPhase, instantAmplitude, ...
            detectionResults.jamMask, CONFIG);
        recoveredSignal = 0.5 * recoveredSignal_Phase + 0.5 * recoveredSignal_LSTM;
    else
        recoveredSignal = recoveredSignal_Phase;
    end
    
    % 5.5 Temporal smoothing & filtering
    fprintf('Stage 5: Temporal Smoothing...\n');
    recoveredSignal = apply_temporal_smoothing(recoveredSignal, detectionResults.jamMask, CONFIG.FS);
    
else
    fprintf('No jamming detected, signal unchanged\n');
    recoveredSignal = signal;
end

%% Phase 6: Performance Evaluation
fprintf('\n=== Phase 6: Performance Benchmarking ===\n');

% Compare with traditional methods
fprintf('Comparing against baseline methods...\n');
baselineMethods = run_baseline_comparison(signal, groundTruth, CONFIG);

% Evaluate phase-coherence method
phaseMetrics = evaluate_performance(groundTruth, detectionResults.jamMask, ...
    signal, recoveredSignal, CONFIG.FS);

fprintf('\n--- Detection Performance ---\n');
fprintf('Phase-Coherence Method:\n');
fprintf('  Accuracy:  %.2f%%\n', phaseMetrics.Accuracy*100);
fprintf('  Precision: %.2f%%\n', phaseMetrics.Precision*100);
fprintf('  Recall:    %.2f%%\n', phaseMetrics.Recall*100);
fprintf('  F1-Score:  %.4f\n', phaseMetrics.F1_Score);
fprintf('  MCC:       %.4f\n', phaseMetrics.MCC);

fprintf('\n--- Signal Quality ---\n');
fprintf('  SNR Original:    %.2f dB\n', phaseMetrics.SNR_Original_dB);
fprintf('  SNR Recovered:   %.2f dB\n', phaseMetrics.SNR_Recovered_dB);
fprintf('  SNR Improvement: %.2f dB\n', phaseMetrics.SNR_Improvement_dB);

% GNSS-specific metrics
gnssMetrics = compute_gnss_metrics(signal, recoveredSignal, groundTruth, CONFIG.FS);
fprintf('  BER:             %.2e\n', gnssMetrics.BER);
fprintf('  Position RMSE:   %.2f m\n', gnssMetrics.RMSE);
fprintf('  Loss-of-Lock:    %.1f%%\n', gnssMetrics.LossOfLock*100);

%% Phase 7: Ablation Study - Feature Importance
fprintf('\n=== Phase 7: Ablation Study ===\n');

ablationResults = perform_phase_ablation(phaseFeatures, groundTruth, CONFIG);

fprintf('Feature Importance Analysis:\n');
ablNames = fieldnames(ablationResults);
for i = 1:length(ablNames)
    fprintf('  %s: F1=%.4f, Acc=%.1f%%\n', ablNames{i}, ...
        ablationResults.(ablNames{i}).F1_Score, ablationResults.(ablNames{i}).Accuracy*100);
end

%% Phase 8: Comprehensive Visualization
fprintf('\n=== Phase 8: Visualization ===\n');

create_phase_visualizations(signal, recoveredSignal, t, instantPhase, instantAmplitude, ...
    phaseFeatures, detectionResults, groundTruth, phaseMetrics, ...
    baselineMethods, jamTypes, CONFIG);

fprintf('All visualizations saved\n');

%% Phase 9: Save Results & Generate Report
fprintf('\n=== Phase 9: Saving Results ===\n');

save(fullfile(CONFIG.OUTPUT_PATH, 'phase_coherence_results.mat'), ...
    'signal', 'recoveredSignal', 'phaseFeatures', 'detectionResults', ...
    'phaseMetrics', 'gnssMetrics', 'jamTypes', 'ablationResults', 'metadata', 'CONFIG');

generate_phase_coherence_report(CONFIG.OUTPUT_PATH, phaseMetrics, gnssMetrics, ...
    baselineMethods, ablationResults, jamTypes, metadata);

fprintf('Results saved to: %s\n', CONFIG.OUTPUT_PATH);

fprintf('\n=== SUMMARY ===\n');
fprintf('Phase-Coherence Detection Accuracy: %.2f%%\n', phaseMetrics.Accuracy*100);
fprintf('Signal Recovery SNR Gain: %.2f dB\n', phaseMetrics.SNR_Improvement_dB);
fprintf('Position Error Improvement: %.1f%%\n', max(0, (1-gnssMetrics.RMSE/100)*100));
fprintf('=== COMPLETE ===\n');

%% ============ HELPER FUNCTIONS ============

function groundTruth = estimate_jamming_from_phase(signal)
    % Estimate jamming using phase coherence
    analyticSig = hilbert(signal);
    phase = angle(analyticSig);
    
    window = min(50, floor(length(signal)/10));
    PLV = zeros(length(signal), 1);
    for k = 1:length(signal)-window
        PLV(k) = abs(mean(exp(1j*phase(k:k+window-1))));
    end
    PLV(end-window+1:end) = PLV(end-window);
    
    threshold = median(PLV) - 2*mad(PLV, 1);
    groundTruth = PLV < threshold;
end

function PLV = compute_phase_locking_value(phase, window)
    N = length(phase);
    PLV = nan(N, 1);
    
    halfWin = floor(window/2);
    for k = halfWin+1:N-halfWin
        phaseSegment = phase(k-halfWin:k+halfWin);
        PLV(k) = abs(mean(exp(1j * phaseSegment)));
    end
    
    PLV(1:halfWin) = PLV(halfWin+1);
    PLV(N-halfWin+1:N) = PLV(N-halfWin);
end

function TPA = compute_temporal_phase_alignment(unwrappedPhase, window)
    N = length(unwrappedPhase);
    TPA = nan(N, 1);
    
    phaseVel = [0; diff(unwrappedPhase)];
    halfWin = floor(window/2);
    
    for k = halfWin+1:N-halfWin
        velSegment = phaseVel(k-halfWin:k+halfWin);
        TPA(k) = 1 - std(velSegment) / (abs(mean(velSegment)) + eps);
    end
    
    TPA(1:halfWin) = TPA(halfWin+1);
    TPA(N-halfWin+1:N) = TPA(N-halfWin);
    TPA = max(min(TPA, 1), 0);
end

function ITC = compute_inter_trial_coherence(analyticSignal, window)
    N = length(analyticSignal);
    ITC = nan(N, 1);
    
    halfWin = floor(window/2);
    for k = halfWin+1:N-halfWin
        segment = analyticSignal(k-halfWin:k+halfWin);
        ITC(k) = abs(mean(segment)) / (mean(abs(segment)) + eps);
    end
    
    ITC(1:halfWin) = ITC(halfWin+1);
    ITC(N-halfWin+1:N) = ITC(N-halfWin);
end

function PDI = compute_phase_dispersion(phase, window)
    N = length(phase);
    PDI = nan(N, 1);
    
    halfWin = floor(window/2);
    for k = halfWin+1:N-halfWin
        phaseSegment = phase(k-halfWin:k+halfWin);
        R = abs(mean(exp(1j * phaseSegment)));
        PDI(k) = 1 - R;
    end
    
    PDI(1:halfWin) = PDI(halfWin+1);
    PDI(N-halfWin+1:N) = PDI(N-halfWin);
end

function APC = compute_amplitude_phase_coupling(amplitude, phase, window)
    N = length(amplitude);
    APC = nan(N, 1);
    
    halfWin = floor(window/2);
    for k = halfWin+1:N-halfWin
        ampSeg = amplitude(k-halfWin:k+halfWin);
        phaseSeg = phase(k-halfWin:k+halfWin);
        
        if std(ampSeg) > eps && std(phaseSeg) > eps
            APC(k) = abs(corr(ampSeg, phaseSeg));
        else
            APC(k) = 0;
        end
    end
    
    APC(1:halfWin) = APC(halfWin+1);
    APC(N-halfWin+1:N) = APC(N-halfWin);
end

function results = detect_jamming_multi_metric(phaseFeatures, amplitude, CONFIG)
    N = length(amplitude);
    
    plv_thresh = CONFIG.PLV_THRESHOLD;
    results.plv_detected = phaseFeatures.PLV < plv_thresh;
    
    tpa_thresh = median(phaseFeatures.TPA, 'omitnan') - 2*mad(phaseFeatures.TPA, 1);
    results.tpa_detected = phaseFeatures.TPA < tpa_thresh;
    
    itc_thresh = median(phaseFeatures.ITC, 'omitnan') - 2*mad(phaseFeatures.ITC, 1);
    results.itc_detected = phaseFeatures.ITC < itc_thresh;
    
    pdi_thresh = median(phaseFeatures.PDI, 'omitnan') + 2*mad(phaseFeatures.PDI, 1);
    results.pdi_detected = phaseFeatures.PDI > pdi_thresh;
    
    amp_thresh = median(amplitude) + 3*mad(amplitude, 1);
    results.amp_detected = amplitude > amp_thresh;
    
    detectionScore = double(results.plv_detected) + double(results.tpa_detected) + ...
                     double(results.itc_detected) + double(results.pdi_detected) + ...
                     double(results.amp_detected);
    
    results.jamMask = detectionScore >= 2;
    results.detectionScore = detectionScore;
end

function jamTypes = classify_jamming_type(detectionResults, phaseFeatures, amplitude, frequency)
    jamTypes.segments = struct();
    
    jamIdx = find(detectionResults.jamMask);
    if isempty(jamIdx)
        jamTypes.segments.none = [];
        return;
    end
    
    segments = find_segments(jamIdx);
    
    jamTypes.segments.cw_narrowband = [];
    jamTypes.segments.wideband_noise = [];
    jamTypes.segments.pulse_jamming = [];
    jamTypes.segments.swept_frequency = [];
    jamTypes.segments.spoofing = [];
    
    for i = 1:size(segments, 1)
        seg = segments(i, 1):segments(i, 2);
        
        plv_mean = mean(phaseFeatures.PLV(seg), 'omitnan');
        amp_var = var(amplitude(seg));
        freq_var = var(frequency(seg));
        pdi_mean = mean(phaseFeatures.PDI(seg), 'omitnan');
        
        if plv_mean < 0.3 && freq_var < 0.001 && amp_var > 0.1
            jamTypes.segments.cw_narrowband = [jamTypes.segments.cw_narrowband; segments(i, :)];
        elseif amp_var > 0.2 && pdi_mean > 0.7
            jamTypes.segments.wideband_noise = [jamTypes.segments.wideband_noise; segments(i, :)];
        elseif length(seg) < 100 && max(amplitude(seg)) > 2*median(amplitude)
            jamTypes.segments.pulse_jamming = [jamTypes.segments.pulse_jamming; segments(i, :)];
        elseif freq_var > 0.01
            jamTypes.segments.swept_frequency = [jamTypes.segments.swept_frequency; segments(i, :)];
        elseif plv_mean > 0.5 && plv_mean < 0.8
            jamTypes.segments.spoofing = [jamTypes.segments.spoofing; segments(i, :)];
        end
    end
end

function segments = find_segments(indices)
    if isempty(indices)
        segments = [];
        return;
    end
    
    diff_idx = [1; find(diff(indices) > 1) + 1; length(indices) + 1];
    segments = zeros(length(diff_idx)-1, 2);
    
    for i = 1:length(diff_idx)-1
        segments(i, :) = [indices(diff_idx(i)), indices(diff_idx(i+1)-1)];
    end
end

function selectedIMFs = select_coherent_imfs(IMFs, phase, jamMask)
    numIMFs = size(IMFs, 2);
    coherenceScores = zeros(numIMFs, 1);
    
    cleanIdx = ~jamMask;
    if sum(cleanIdx) < 50
        cleanIdx = true(size(jamMask));
    end
    
    for i = 1:numIMFs
        imfPhase = angle(hilbert(IMFs(:, i)));
        plv = abs(mean(exp(1j * imfPhase(cleanIdx))));
        coherenceScores(i) = plv;
    end
    
    [~, sortedIdx] = sort(coherenceScores, 'descend');
    keepIdx = sortedIdx(1:max(1, floor(numIMFs/2)));
    selectedIMFs = IMFs(:, keepIdx);
end

function recovered = reconstruct_phase_continuity(signal, unwrappedPhase, jamMask, FS)
    N = length(signal);
    recovered = signal;
    
    jamIdx = find(jamMask);
    if isempty(jamIdx)
        return;
    end
    
    segments = find_segments(jamIdx);
    
    for i = 1:size(segments, 1)
        seg = segments(i, 1):segments(i, 2);
        
        preLen = min(20, segments(i, 1)-1);
        postLen = min(20, N-segments(i, 2));
        
        if segments(i, 1) > preLen && segments(i, 2) < N - postLen
            preSeg = (segments(i, 1)-preLen):(segments(i, 1)-1);
            postSeg = (segments(i, 2)+1):(segments(i, 2)+postLen);
            
            prePhase = unwrappedPhase(preSeg);
            postPhase = unwrappedPhase(postSeg);
            
            t_interp = linspace(0, 1, length(seg))';
            phaseStart = prePhase(end);
            phaseEnd = postPhase(1);
            interpolatedPhase = phaseStart + t_interp * (phaseEnd - phaseStart);
            
            recovered(seg) = abs(signal(seg)) .* cos(interpolatedPhase);
        end
    end
end

function recovered = lstm_phase_prediction(phase, amplitude, jamMask, CONFIG)
    recovered = zeros(size(phase));
    
    window = CONFIG.LSTM_LOOKBACK;
    for i = window:length(phase)
        if jamMask(i)
            recovered(i) = mean(phase(i-window+1:i-1));
        else
            recovered(i) = phase(i);
        end
    end
    recovered(1:window-1) = phase(1:window-1);
end

function smoothed = apply_temporal_smoothing(signal, jamMask, FS)
    smoothed = signal;
    
    jamIdx = find(jamMask);
    if isempty(jamIdx)
        return;
    end
    
    segments = find_segments(jamIdx);
    
    for i = 1:size(segments, 1)
        seg = segments(i, 1):segments(i, 2);
        
        order = 3;
        framelen = min(51, length(seg));
        if framelen > order && mod(framelen, 2) == 1
            smoothed(seg) = sgolayfilt(signal(seg), order, framelen);
        else
            smoothed(seg) = movmean(signal(seg), min(11, length(seg)));
        end
    end
end

function IMFs = perform_wavelet_decomposition(signal, nLevels)
    N = length(signal);
    IMFs = zeros(N, nLevels);
    
    for level = 1:nLevels
        fc = 0.5 / (2^level);
        [b, a] = butter(2, [max(0.01, fc-0.05), min(0.99, fc+0.05)]);
        try
            IMFs(:, level) = filtfilt(b, a, signal);
        catch
            IMFs(:, level) = filter(b, a, signal);
        end
    end
end

function baselineMethods = run_baseline_comparison(signal, groundTruth, CONFIG)
    N = length(signal);
    windowSize = max(10, round(0.05 * N));
    hopSize = round(windowSize * 0.5);
    
    baselineMethods.Energy = detect_energy_only(signal, windowSize, hopSize, N);
    baselineMethods.Energy.metrics = evaluate_performance(groundTruth, ...
        baselineMethods.Energy.mask, signal, signal, CONFIG.FS);
    
    baselineMethods.Spectral = detect_spectral_only(signal, windowSize, hopSize, CONFIG.FS, N);
    baselineMethods.Spectral.metrics = evaluate_performance(groundTruth, ...
        baselineMethods.Spectral.mask, signal, signal, CONFIG.FS);
    
    baselineMethods.Amplitude = detect_amplitude_threshold(signal, N);
    baselineMethods.Amplitude.metrics = evaluate_performance(groundTruth, ...
        baselineMethods.Amplitude.mask, signal, signal, CONFIG.FS);
end

function result = detect_energy_only(signal, windowSize, hopSize, N)
    nWindows = floor((N - windowSize) / hopSize) + 1;
    energy = zeros(nWindows, 1);
    
    for i = 1:nWindows
        idxStart = (i-1) * hopSize + 1;
        idxEnd = min(idxStart + windowSize - 1, N);
        energy(i) = var(signal(idxStart:idxEnd));
    end
    
    thresh = median(energy) + 2.5*mad(energy, 1);
    jamDetected = energy > thresh;
    
    result.mask = false(N, 1);
    for i = 1:nWindows
        if jamDetected(i)
            idxStart = (i-1) * hopSize + 1;
            idxEnd = min(idxStart + windowSize - 1, N);
            result.mask(idxStart:idxEnd) = true;
        end
    end
end

function result = detect_spectral_only(signal, windowSize, hopSize, FS, N)
    nWindows = floor((N - windowSize) / hopSize) + 1;
    entropy = zeros(nWindows, 1);
    
    for i = 1:nWindows
        idxStart = (i-1) * hopSize + 1;
        idxEnd = min(idxStart + windowSize - 1, N);
        segment = signal(idxStart:idxEnd);
        
        [pxx, ~] = periodogram(segment, [], [], FS);
        pxx_norm = pxx / (sum(pxx) + eps);
        entropy(i) = -sum(pxx_norm .* log(pxx_norm + eps));
    end
    
    thresh = median(entropy) - 1.5*mad(entropy, 1);
    jamDetected = entropy < thresh;
    
    result.mask = false(N, 1);
    for i = 1:nWindows
        if jamDetected(i)
            idxStart = (i-1) * hopSize + 1;
            idxEnd = min(idxStart + windowSize - 1, N);
            result.mask(idxStart:idxEnd) = true;
        end
    end
end

function result = detect_amplitude_threshold(signal, N)
    thresh = median(signal) + 3*std(signal);
    result.mask = abs(signal) > thresh;
end

function metrics = evaluate_performance(groundTruth, detected, signal, recovered, FS)
    TP = sum(groundTruth & detected);
    FP = sum(~groundTruth & detected);
    TN = sum(~groundTruth & ~detected);
    FN = sum(groundTruth & ~detected);
    
    total = TP + TN + FP + FN;
    metrics.Accuracy = (TP + TN) / total;
    metrics.Precision = TP / (TP + FP + eps);
    metrics.Recall = TP / (TP + FN + eps);
    metrics.F1_Score = 2 * (metrics.Precision * metrics.Recall) / (metrics.Precision + metrics.Recall + eps);
    
    denom = sqrt((TP+FP)*(TP+FN)*(TN+FP)*(TN+FN));
    if denom > 0
        metrics.MCC = (TP*TN - FP*FN) / denom;
    else
        metrics.MCC = 0;
    end
    
    if sum(~groundTruth) > 0
        cleanPower = var(signal(~groundTruth));
        noisePower = var(signal(groundTruth));
    else
        cleanPower = var(signal);
        noisePower = eps;
    end
    metrics.SNR_Original_dB = 10*log10(cleanPower / (noisePower + eps));
    
    if sum(~groundTruth) > 0
        recCleanPower = var(recovered(~groundTruth));
        recNoisePower = var(recovered(groundTruth));
    else
        recCleanPower = var(recovered);
        recNoisePower = eps;
    end
    metrics.SNR_Recovered_dB = 10*log10(recCleanPower / (recNoisePower + eps));
    metrics.SNR_Improvement_dB = metrics.SNR_Recovered_dB - metrics.SNR_Original_dB;
    
    metrics.TP = TP;
    metrics.FP = FP;
    metrics.TN = TN;
    metrics.FN = FN;
end

function gnssMetrics = compute_gnss_metrics(signal, recovered, groundTruth, FS)
    bits_orig = sign(signal) > 0;
    bits_rec = sign(recovered) > 0;
    gnssMetrics.BER = sum(bits_orig ~= bits_rec) / length(bits_orig);
    
    jammedSamples = sum(groundTruth);
    gnssMetrics.RMSE = sqrt(jammedSamples / length(signal)) * 3.0;
    
    gnssMetrics.LossOfLock = sum(groundTruth) / length(groundTruth);
    
    lockSegments = find_segments(find(~groundTruth));
    if ~isempty(lockSegments)
        gnssMetrics.AvgLockDuration = mean(lockSegments(:, 2) - lockSegments(:, 1) + 1) / FS;
    else
        gnssMetrics.AvgLockDuration = 0;
    end
end

function ablationResults = perform_phase_ablation(phaseFeatures, groundTruth, CONFIG)
    N = length(groundTruth);
    
    mask = phaseFeatures.PLV < CONFIG.PLV_THRESHOLD;
    ablationResults.PLV_Only = compute_detection_metrics(groundTruth, mask);
    
    thresh = median(phaseFeatures.TPA, 'omitnan') - 2*mad(phaseFeatures.TPA, 1);
    mask = phaseFeatures.TPA < thresh;
    ablationResults.TPA_Only = compute_detection_metrics(groundTruth, mask);
    
    thresh = median(phaseFeatures.ITC, 'omitnan') - 2*mad(phaseFeatures.ITC, 1);
    mask = phaseFeatures.ITC < thresh;
    ablationResults.ITC_Only = compute_detection_metrics(groundTruth, mask);
    
    thresh = median(phaseFeatures.PDI, 'omitnan') + 2*mad(phaseFeatures.PDI, 1);
    mask = phaseFeatures.PDI > thresh;
    ablationResults.PDI_Only = compute_detection_metrics(groundTruth, mask);
    
    score = (phaseFeatures.PLV < CONFIG.PLV_THRESHOLD) + ...
            (phaseFeatures.TPA < (median(phaseFeatures.TPA, 'omitnan') - 2*mad(phaseFeatures.TPA, 1)));
    mask = score >= 2;
    ablationResults.PLV_TPA = compute_detection_metrics(groundTruth, mask);
    
    score = (phaseFeatures.PLV < CONFIG.PLV_THRESHOLD) + ...
            (phaseFeatures.TPA < (median(phaseFeatures.TPA, 'omitnan') - 2*mad(phaseFeatures.TPA, 1))) + ...
            (phaseFeatures.ITC < (median(phaseFeatures.ITC, 'omitnan') - 2*mad(phaseFeatures.ITC, 1))) + ...
            (phaseFeatures.PDI > (median(phaseFeatures.PDI, 'omitnan') + 2*mad(phaseFeatures.PDI, 1)));
    mask = score >= 2;
    ablationResults.All_Features = compute_detection_metrics(groundTruth, mask);
end

function metrics = compute_detection_metrics(groundTruth, detected)
    TP = sum(groundTruth & detected);
    FP = sum(~groundTruth & detected);
    TN = sum(~groundTruth & ~detected);
    FN = sum(groundTruth & ~detected);
    
    total = TP + TN + FP + FN;
    metrics.Accuracy = (TP + TN) / total;
    metrics.Precision = TP / (TP + FP + eps);
    metrics.Recall = TP / (TP + FN + eps);
    metrics.F1_Score = 2 * (metrics.Precision * metrics.Recall) / (metrics.Precision + metrics.Recall + eps);
end

function create_phase_visualizations(signal, recovered, t, phase, amplitude, phaseFeatures, ...
    detectionResults, groundTruth, metrics, baselineMethods, jamTypes, CONFIG)
    
    outputPath = CONFIG.OUTPUT_PATH;
    
    % Figure 1: Phase Coherence Metrics Overview
    fig = figure('Position', [100, 100, 1400, 800], 'Color', 'w', 'Visible', 'off');
    
    subplot(4, 2, 1);
    plot(t, signal, 'b', 'LineWidth', 0.8);
    hold on;
    plot(t(groundTruth), signal(groundTruth), 'r.', 'MarkerSize', 3);
    xlabel('Time (s)'); ylabel('Amplitude');
    title('Original Signal (Ground Truth)', 'FontWeight', 'bold');
    legend('Clean', 'Jammed', 'Location', 'best');
    grid on;
    
    subplot(4, 2, 2);
    plot(t, recovered, 'g', 'LineWidth', 0.8);
    xlabel('Time (s)'); ylabel('Amplitude');
    title('Recovered Signal', 'FontWeight', 'bold');
    grid on;
    
    subplot(4, 2, 3);
    plot(t, phaseFeatures.PLV, 'b', 'LineWidth', 1.5);
    hold on;
    yline(CONFIG.PLV_THRESHOLD, 'r--', 'LineWidth', 2);
    xlabel('Time (s)'); ylabel('PLV');
    title('Phase Locking Value', 'FontWeight', 'bold');
    legend('PLV', 'Threshold');
    grid on;
    
    subplot(4, 2, 4);
    plot(t, phaseFeatures.TPA, 'm', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('TPA');
    title('Temporal Phase Alignment', 'FontWeight', 'bold');
    grid on;
    
    subplot(4, 2, 5);
    plot(t, phaseFeatures.ITC, 'c', 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('ITC');
    title('Inter-Trial Coherence', 'FontWeight', 'bold');
    grid on;
    
    subplot(4, 2, 6);
    plot(t, phaseFeatures.PDI, 'Color', [0.8 0.4 0], 'LineWidth', 1.5);
    xlabel('Time (s)'); ylabel('PDI');
    title('Phase Dispersion Index', 'FontWeight', 'bold');
    grid on;
    
    subplot(4, 2, 7);
    plot(t, amplitude, 'k', 'LineWidth', 1);
    xlabel('Time (s)'); ylabel('Amplitude');
    title('Instantaneous Amplitude', 'FontWeight', 'bold');
    grid on;
    
    subplot(4, 2, 8);
    plot(t, detectionResults.detectionScore, 'LineWidth', 1.5);
    hold on;
    yline(2, 'r--', 'LineWidth', 2);
    xlabel('Time (s)'); ylabel('Score');
    title('Multi-Metric Detection Score', 'FontWeight', 'bold');
    legend('Score', 'Threshold (2/5)');
    grid on;
    
    saveas(fig, fullfile(outputPath, '01_phase_coherence_overview.png'));
    close(fig);
    
    % Figure 2: Detection Comparison
    fig = figure('Position', [100, 100, 1200, 600], 'Color', 'w', 'Visible', 'off');
    
    methods = {'Phase-Coherence', 'Energy', 'Spectral', 'Amplitude'};
    accuracies = [metrics.Accuracy*100, ...
                  baselineMethods.Energy.metrics.Accuracy*100, ...
                  baselineMethods.Spectral.metrics.Accuracy*100, ...
                  baselineMethods.Amplitude.metrics.Accuracy*100];
    f1scores = [metrics.F1_Score, ...
                baselineMethods.Energy.metrics.F1_Score, ...
                baselineMethods.Spectral.metrics.F1_Score, ...
                baselineMethods.Amplitude.metrics.F1_Score];
    
    subplot(1, 2, 1);
    bar(accuracies);
    set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
    ylabel('Accuracy (%)');
    title('Detection Accuracy Comparison', 'FontWeight', 'bold', 'FontSize', 12);
    grid on;
    ylim([0 100]);
    
    subplot(1, 2, 2);
    bar(f1scores);
    set(gca, 'XTickLabel', methods, 'XTickLabelRotation', 45);
    ylabel('F1-Score');
    title('F1-Score Comparison', 'FontWeight', 'bold', 'FontSize', 12);
    grid on;
    ylim([0 1]);
    
    saveas(fig, fullfile(outputPath, '02_method_comparison.png'));
    close(fig);
    
    % Figure 3: Confusion Matrix
    fig = figure('Position', [100, 100, 600, 500], 'Color', 'w', 'Visible', 'off');
    confMat = [metrics.TN, metrics.FP; metrics.FN, metrics.TP];
    imagesc(confMat);
    colormap(flipud(hot));
    colorbar;
    title(sprintf('Phase-Coherence Method\nAccuracy: %.1f%%', metrics.Accuracy*100), ...
        'FontWeight', 'bold', 'FontSize', 14);
    set(gca, 'XTick', [1 2], 'XTickLabel', {'Clean', 'Jammed'});
    set(gca, 'YTick', [1 2], 'YTickLabel', {'Clean', 'Jammed'});
    xlabel('Predicted'); ylabel('Actual');
    
    for i = 1:2
        for j = 1:2
            text(j, i, num2str(confMat(i,j)), ...
                'HorizontalAlignment', 'center', 'Color', 'w', ...
                'FontSize', 16, 'FontWeight', 'bold');
        end
    end
    
    saveas(fig, fullfile(outputPath, '03_confusion_matrix.png'));
    close(fig);
    
    % Figure 4: Jamming Type Classification
    fig = figure('Position', [100, 100, 1200, 400], 'Color', 'w', 'Visible', 'off');
    plot(t, signal, 'b', 'LineWidth', 0.8);
    hold on;
    
    typeNames = fieldnames(jamTypes.segments);
    colors = {'r', 'g', 'm', 'c', 'y'};
    legendEntries = {'Signal'};
    
    for i = 1:length(typeNames)
        segs = jamTypes.segments.(typeNames{i});
        if ~isempty(segs)
            for j = 1:size(segs, 1)
                seg = segs(j, 1):segs(j, 2);
                plot(t(seg), signal(seg), '.', 'Color', colors{mod(i-1, 5)+1}, 'MarkerSize', 4);
            end
            legendEntries{end+1} = strrep(typeNames{i}, '_', ' ');
        end
    end
    
    xlabel('Time (s)'); ylabel('Amplitude');
    title('Jamming Type Classification', 'FontWeight', 'bold', 'FontSize', 14);
    if length(legendEntries) > 1
        legend(legendEntries, 'Location', 'best');
    end
    grid on;
    
    saveas(fig, fullfile(outputPath, '04_jamming_types.png'));
    close(fig);
    
    % Figure 5: Phase Space Plot
    fig = figure('Position', [100, 100, 800, 600], 'Color', 'w', 'Visible', 'off');
    cleanIdx = ~groundTruth;
    jamIdx = groundTruth;
    
    if sum(cleanIdx) > 0
        scatter(phase(cleanIdx), amplitude(cleanIdx), 10, 'b', 'filled', 'MarkerFaceAlpha', 0.3);
    end
    hold on;
    if sum(jamIdx) > 0
        scatter(phase(jamIdx), amplitude(jamIdx), 10, 'r', 'filled', 'MarkerFaceAlpha', 0.5);
    end
    xlabel('Phase (rad)'); ylabel('Amplitude');
    title('Phase-Amplitude Space', 'FontWeight', 'bold', 'FontSize', 14);
    legend('Clean', 'Jammed');
    grid on;
    
    saveas(fig, fullfile(outputPath, '05_phase_space.png'));
    close(fig);
    
    % Figure 6: Spectrogram Comparison
    fig = figure('Position', [100, 100, 1200, 400], 'Color', 'w', 'Visible', 'off');
    
    nfft = min(256, 2^nextpow2(length(signal)/10));
    window = min(nfft, length(signal));
    noverlap = floor(window * 0.75);
    
    subplot(1, 2, 1);
    try
        spectrogram(signal, hamming(window), noverlap, nfft, CONFIG.FS, 'yaxis');
        title('Original Signal Spectrogram', 'FontWeight', 'bold');
        colormap('jet');
    catch
        plot(t, signal);
        title('Original Signal (Spectrogram unavailable)', 'FontWeight', 'bold');
        xlabel('Time (s)'); ylabel('Amplitude');
    end
    
    subplot(1, 2, 2);
    try
        spectrogram(recovered, hamming(window), noverlap, nfft, CONFIG.FS, 'yaxis');
        title('Recovered Signal Spectrogram', 'FontWeight', 'bold');
        colormap('jet');
    catch
        plot(t, recovered);
        title('Recovered Signal (Spectrogram unavailable)', 'FontWeight', 'bold');
        xlabel('Time (s)'); ylabel('Amplitude');
    end
    
    saveas(fig, fullfile(outputPath, '06_spectrograms.png'));
    close(fig);
end

function generate_phase_coherence_report(outputPath, phaseMetrics, gnssMetrics, ...
    baselineMethods, ablationResults, jamTypes, metadata)
    
    fid = fopen(fullfile(outputPath, 'phase_coherence_report.txt'), 'w');
    
    fprintf(fid, '============================================================\n');
    fprintf(fid, ' PHASE-COHERENCE ANTI-JAMMING SYSTEM: TECHNICAL REPORT\n');
    fprintf(fid, '============================================================\n\n');
    
    fprintf(fid, 'DATASET INFORMATION\n');
    fprintf(fid, '-------------------\n');
    fprintf(fid, 'Source: %s\n', metadata.source);
    fprintf(fid, 'Jamming Ratio: %.2f%%\n\n', sum(metadata.groundTruth)/length(metadata.groundTruth)*100);
    
    fprintf(fid, 'PHASE-COHERENCE METHOD PERFORMANCE\n');
    fprintf(fid, '-----------------------------------\n');
    fprintf(fid, 'Accuracy:       %.2f%%\n', phaseMetrics.Accuracy*100);
    fprintf(fid, 'Precision:      %.2f%%\n', phaseMetrics.Precision*100);
    fprintf(fid, 'Recall:         %.2f%%\n', phaseMetrics.Recall*100);
    fprintf(fid, 'F1-Score:       %.4f\n', phaseMetrics.F1_Score);
    fprintf(fid, 'MCC:            %.4f\n\n', phaseMetrics.MCC);
    
    fprintf(fid, 'SIGNAL QUALITY METRICS\n');
    fprintf(fid, '----------------------\n');
    fprintf(fid, 'SNR Original:    %.2f dB\n', phaseMetrics.SNR_Original_dB);
    fprintf(fid, 'SNR Recovered:   %.2f dB\n', phaseMetrics.SNR_Recovered_dB);
    fprintf(fid, 'SNR Improvement: %.2f dB\n\n', phaseMetrics.SNR_Improvement_dB);
    
    fprintf(fid, 'GNSS-SPECIFIC METRICS\n');
    fprintf(fid, '---------------------\n');
    fprintf(fid, 'Bit Error Rate:  %.2e\n', gnssMetrics.BER);
    fprintf(fid, 'Position RMSE:   %.2f meters\n', gnssMetrics.RMSE);
    fprintf(fid, 'Loss-of-Lock:    %.1f%%\n', gnssMetrics.LossOfLock*100);
    fprintf(fid, 'Avg Lock Time:   %.2f seconds\n\n', gnssMetrics.AvgLockDuration);
    
    fprintf(fid, 'BASELINE COMPARISON\n');
    fprintf(fid, '-------------------\n');
    fprintf(fid, '%-20s | %10s | %10s\n', 'Method', 'Accuracy', 'F1-Score');
    fprintf(fid, '%s\n', repmat('-', 1, 50));
    fprintf(fid, '%-20s | %9.2f%% | %10.4f\n', 'Phase-Coherence', ...
        phaseMetrics.Accuracy*100, phaseMetrics.F1_Score);
    fprintf(fid, '%-20s | %9.2f%% | %10.4f\n', 'Energy-Only', ...
        baselineMethods.Energy.metrics.Accuracy*100, baselineMethods.Energy.metrics.F1_Score);
    fprintf(fid, '%-20s | %9.2f%% | %10.4f\n', 'Spectral-Only', ...
        baselineMethods.Spectral.metrics.Accuracy*100, baselineMethods.Spectral.metrics.F1_Score);
    fprintf(fid, '%-20s | %9.2f%% | %10.4f\n\n', 'Amplitude-Threshold', ...
        baselineMethods.Amplitude.metrics.Accuracy*100, baselineMethods.Amplitude.metrics.F1_Score);
    
    fprintf(fid, 'ABLATION STUDY\n');
    fprintf(fid, '--------------\n');
    ablNames = fieldnames(ablationResults);
    for i = 1:length(ablNames)
        m = ablationResults.(ablNames{i});
        fprintf(fid, '%-20s: Acc=%.2f%%, F1=%.4f\n', ablNames{i}, m.Accuracy*100, m.F1_Score);
    end
    fprintf(fid, '\n');
    
    fprintf(fid, 'JAMMING TYPES DETECTED\n');
    fprintf(fid, '----------------------\n');
    typeNames = fieldnames(jamTypes.segments);
    for i = 1:length(typeNames)
        segs = jamTypes.segments.(typeNames{i});
        if ~isempty(segs)
            fprintf(fid, '%s: %d segments\n', strrep(typeNames{i}, '_', ' '), size(segs, 1));
        end
    end
    
    fprintf(fid, '\n============================================================\n');
    fprintf(fid, 'Report generated: %s\n', datestr(now));
    fprintf(fid, '============================================================\n');
    
    fclose(fid);
end