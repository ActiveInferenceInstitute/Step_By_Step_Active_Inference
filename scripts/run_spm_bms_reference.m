function run_spm_bms_reference(spm_root, out_path)
% Compare both models on a fixed synthetic evidence matrix from six participants.
addpath(spm_root, '-begin');
if ~strcmp(which('spm_BMS'), fullfile(spm_root, 'spm_BMS.m'))
    error('The group model comparison did not resolve to the supplied SPM checkout.');
end
evidence = [-3.2 -4.7; -4.2 -2.7; -3.9 -2.45; -1.7 -2.2; -2.9 -2.92; -5.2 -2.6];
[counts, expected, exceedance, protected, omnibus] = spm_BMS(evidence);
metadata = struct('runtime', version, 'architecture', computer, ...
    'spm_revision', '3085dac00ac804adb190a7e82c6ef11866c8af02');
if exist('OCTAVE_VERSION', 'builtin')
    metadata.engine = 'GNU Octave';
else
    metadata.engine = 'MATLAB';
end
save(out_path, 'evidence', 'counts', 'expected', 'exceedance', 'protected', 'omnibus', 'metadata', '-v7');
end
