function run_supplement_reference(author_dir, spm_dir, output_path)
% Execute the deterministic sections of the publication-era companion.
% author_dir and spm_dir point to the verified, unmodified source checkouts.
% Only numeric arrays and engine metadata are written to output_path.
previous_path = path;
scratch = tempname;
mkdir(scratch);
cleanup_scratch = onCleanup(@() rmdir(scratch, 's')); %#ok<NASGU>
cleanup_path = onCleanup(@() path(previous_path)); %#ok<NASGU>
addpath(spm_dir, fullfile(spm_dir, 'toolbox', 'DEM'));

eval(section(author_dir, 'VFE_calculation_example', 10, 138));
suite.vfe = struct('posterior', Posterior, 'evidence', Marginal_probability, ...
    'initial', Initial_F, 'minimum', Minimized_F);

write_helper(scratch, 'col_norm', section(author_dir, 'EFE_learning_novelty_term', 100, 105));
addpath(scratch);
eval(section(author_dir, 'EFE_learning_novelty_term', 13, 96));
suite.novelty = [Novelty_smallCP; Novelty_intermediateCP; Novelty_largeCP];

eval(section(author_dir, 'EFE_Precision_Updating', 18, 70));
suite.precision = struct('posterior', policies_neural, 'gamma', gamma_dopamine);

eval(section(author_dir, 'Prediction_error_example', 14, 63));
suite.state_error = struct('posterior', s, 'error', state_error, 'depolarization', v);
eval(section(author_dir, 'Prediction_error_example', 74, 118));
suite.risk = [risk_1; risk_2];
suite.ambiguity = [ambiguity_1; ambiguity_2];

appendix_helpers = fullfile(scratch, 'appendix');
mkdir(appendix_helpers);
write_helper(appendix_helpers, 'nat_log', ...
    section(author_dir, 'Pencil_and_paper_exercise_solutions', 108, 110));
addpath(appendix_helpers);
eval(section(author_dir, 'Pencil_and_paper_exercise_solutions', 20, 37));
suite.static_posterior = s;
clear o Qs
eval(section(author_dir, 'Pencil_and_paper_exercise_solutions', 53, 99));
suite.dynamic_posterior = Qs;
rmpath(appendix_helpers);
clear nat_log

message_helpers = fullfile(scratch, 'message');
mkdir(message_helpers);
write_helper(message_helpers, 'nat_log', ...
    section(author_dir, 'Message_passing_example', 283, 285));
addpath(message_helpers);
clear o Qs
eval(section(author_dir, 'Message_passing_example', 60, 121));
suite.all_observed = qs;
clear o Qs
eval(section(author_dir, 'Message_passing_example', 154, 226));
suite.sequential = struct('posterior', xn, 'error', epsilon);

if exist('OCTAVE_VERSION', 'builtin')
    engine = 'GNU Octave';
else
    engine = 'MATLAB';
end
engine_version = version;
[spm_name, spm_release] = spm('Ver', '', 1);
save(output_path, 'suite', 'engine', 'engine_version', 'spm_name', 'spm_release', '-v7');
end

function source = section(root, name, first_line, last_line)
file = fullfile(root, [name '.m']);
lines = regexp(fileread(file), '\r?\n', 'split');
assert(numel(lines) >= last_line, 'Unexpected source length for %s', file);
source = [strjoin(lines(first_line:last_line), sprintf('\n')), sprintf('\n')];
end

function write_helper(directory, name, text)
file = fopen(fullfile(directory, [name '.m']), 'w');
assert(file ~= -1, 'Could not create helper %s', name);
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file, '%s', text);
end
