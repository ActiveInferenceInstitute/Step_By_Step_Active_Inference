function run_spm_optimizer_reference(author, spm_root, flat_path, fitting_path, out_dir)
% Fit the same observed history with the pinned author's original optimizer.
addpath(spm_root, fullfile(spm_root, 'toolbox', 'DEM'));
addpath(author, '-begin');
flat = load(flat_path, 'flat_input', 'metadata');
witness = load(fitting_path, 'fit', 'metadata');
if ~strcmp(flat.metadata.author_revision, witness.metadata.author_revision) || ...
        ~strcmp(flat.metadata.spm_revision, witness.metadata.spm_revision)
    error('Flat and fitting witnesses use different source revisions.');
end
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end

% The authored estimator creates a figure unless M.nograph is set. Use
% a temporary wrapper with that flag enabled. Solver and objective stay intact.
source = fileread(fullfile(author, 'Estimate_parameters.m'));
name = 'Estimate_parameters_headless';
source = strrep(source, 'function [DCM] = Estimate_parameters(DCM)', ...
    ['function [DCM] = ' name '(DCM)']);
source = strrep(source, '[Ep,Cp,F] = spm_nlsi_Newton', ...
    sprintf('M.nograph = true;\n[Ep,Cp,F] = spm_nlsi_Newton'));
if isempty(strfind(source, ['function [DCM] = ' name])) || ...
        isempty(strfind(source, 'M.nograph = true;'))
    error('The pinned estimator did not match the headless adapter.');
end
temporary = tempname();
mkdir(temporary);
cleanup = onCleanup(@() rmdir(temporary, 's'));
wrapped = fopen(fullfile(temporary, [name '.m']), 'w');
if wrapped < 0
    error('Could not create the temporary headless estimator.');
end
fwrite(wrapped, source);
fclose(wrapped);
addpath(temporary, '-begin');
cleanup_path = onCleanup(@() rmpath(temporary));

observations = witness.fit.observations;
actions = witness.fit.actions;
metadata = witness.metadata;
metadata.runtime = version;
metadata.architecture = computer;
if exist('OCTAVE_VERSION', 'builtin')
    metadata.engine = 'GNU Octave';
else
    metadata.engine = 'MATLAB';
end
metadata.optimizer = 'Original Estimate_parameters with M.nograph enabled';
base = flat.flat_input;
base.la_true = 1;
base.rs_true = 6;
parameters = {'alpha', 'rs', 'eta'};
for count = 2:3
    DCM = struct();
    DCM.MDP = base;
    DCM.field = parameters(1:count);
    DCM.U = observations;
    DCM.Y = actions;
    rng(witness.fit.seed, 'twister');
    DCM = feval(name, DCM);
    posterior = DCM.Ep;
    covariance = DCM.Cp;
    evidence = DCM.F;
    parameter_names = DCM.field;
    save(fullfile(out_dir, sprintf('optimizer-%d.mat', count)), ...
        'posterior', 'covariance', 'evidence', 'parameter_names', ...
        'observations', 'actions', 'metadata', '-v7');
end
end
