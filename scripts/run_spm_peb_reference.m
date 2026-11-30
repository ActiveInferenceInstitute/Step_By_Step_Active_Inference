function run_spm_peb_reference(spm_root, out_path)
% Full-rank tutorial group fit and explicitly supplied reduction masks.
% Supply absolute paths and use the reviewed SPM12 r7771 checkout.
addpath(spm_root, '-begin');
if ~strcmp(which('spm_dcm_peb'), fullfile(spm_root, 'spm_dcm_peb.m')) || ...
        ~strcmp(which('spm_log_evidence_reduce'), fullfile(spm_root, 'spm_log_evidence_reduce.m'))
    error('The group routines did not resolve to the supplied SPM checkout.');
end

original_directory = pwd;
temporary = tempname();
mkdir(temporary);
cd(temporary);
cleanup = onCleanup(@() cleanup_peb(temporary, original_directory));
metadata = struct('runtime', version, 'architecture', computer, ...
    'spm_revision', '3085dac00ac804adb190a7e82c6ef11866c8af02');
if exist('OCTAVE_VERSION', 'builtin')
    metadata.engine = 'GNU Octave';
    % Base Octave has no SPM spm_unlink MEX. Use the portable temporary-file
    % removal operation for the source solver's private scratch file.
    file = fopen(fullfile(temporary, 'spm_unlink.m'), 'w');
    if file < 0
        error('Could not create the temporary unlink adapter.');
    end
    fprintf(file, ['function spm_unlink(path)\n' ...
        'assert(strcmp(path, ''tmp.mat''));\n' ...
        'if exist(path, ''file''), delete(path); end\nend\n']);
    fclose(file);
    addpath(temporary, '-begin');
else
    metadata.engine = 'MATLAB';
end

prior = [log(16), log(5), 0];
prior_covariance = eye(3)/4;
positions = [0.15 -0.25 0.06; 0.21 -0.20 0.15; 0.16 -0.14 0.03; ...
    -0.11 0.11 -0.03; -0.19 0.14 -0.12; -0.15 0.21 -0.05] + repmat(prior, 6, 1);
variances = [0.05 0.09 0.11; 0.07 0.08 0.06; 0.09 0.10 0.07; ...
    0.05 0.06 0.13; 0.08 0.10 0.11; 0.07 0.12 0.05];
age = [22; 29; 35; 24; 37; 47];
design = [ones(6,1), [1;1;1;-1;-1;-1], age - mean(age)];
log_evidence = -4 * ones(6,1);
names = {'alpha','rs','eta'};
first_prior = cell2struct(num2cell(prior), names, 2);
covariances = zeros(3,3,6);
subjects = cell(6,1);
for subject = 1:6
    covariances(:,:,subject) = diag(variances(subject,:));
    subjects{subject} = struct('M', struct('pE', first_prior, 'pC', prior_covariance), ...
        'Ep', cell2struct(num2cell(positions(subject,:)), names, 2), ...
        'Cp', covariances(:,:,subject), 'F', log_evidence(subject));
end
settings = struct('X', design, 'beta', 16, 'hE', 0, 'hC', 1/16, 'Q', 'all', 'noplot', true);
fit = spm_dcm_peb(subjects, settings, names);
coefficients = full(fit.Ep);
covariance = full(fit.Cp);
log_precision = full(fit.Eh);
free_energy = fit.F;
group_prior = full(fit.M.pE);
group_prior_covariance = full(fit.M.pC);
parameter_names = fit.Pnames;
reduction_keep = true(5,9);
reduction_keep(2,7:9) = false;  % age
reduction_keep(3,4:6) = false;  % group
reduction_keep(4,[4,6,8]) = false;
reduction_keep(5,1) = false;    % one intercept
reduction_log_evidence = zeros(5,1);
reduction_means = zeros(9,5);
reduction_covariances = zeros(9,9,5);
for index = 1:size(reduction_keep, 1)
    keep = diag(double(reduction_keep(index,:)));
    [reduction_log_evidence(index), reduction_means(:,index), reduction_covariances(:,:,index)] = ...
        spm_log_evidence_reduce(coefficients(:), covariance, group_prior, ...
        group_prior_covariance, keep * group_prior, keep * group_prior_covariance * keep);
end
save(out_path, 'metadata', 'positions', 'covariances', 'design', ...
    'prior', 'prior_covariance', 'log_evidence', 'coefficients', 'covariance', ...
    'log_precision', 'free_energy', 'group_prior', 'group_prior_covariance', 'parameter_names', ...
    'reduction_keep', 'reduction_log_evidence', 'reduction_means', 'reduction_covariances', '-v7');
end

function cleanup_peb(temporary, original_directory)
cd(original_directory);
if exist('OCTAVE_VERSION', 'builtin'), rmpath(temporary); end
rmdir(temporary, 's');
end
