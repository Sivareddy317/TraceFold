"""Step 4b: verify raw LLM outputs against HumanEval tests (Windows/Linux/Colab safe)."""
import ast, json, os, re, subprocess, sys, tempfile
import pandas as pd
try:
    clean, src_of
except NameError:
    from calibration_harness import clean, src_of
from llm_generate import load_rows

def extract_code(resp):
    m = re.search(r'```(?:python|py)?\s*\n(.*?)```', resp, re.S)
    return (m.group(1) if m else resp).strip() + '\n'

def passes(code, test, name, timeout=10):
    prog = 'from typing import *\nimport math\n' + code + '\n\n' + test + f'\n\ncheck({name})\n'
    fd, path = tempfile.mkstemp(suffix='.py')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(prog)
        return subprocess.run([sys.executable, path], capture_output=True, timeout=timeout).returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        if os.path.exists(path):
            os.unlink(path)

def check(rec, row):
    code = extract_code(rec['response'])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return 'syntax_error', None
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    extra = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))
             and not (isinstance(n, ast.Expr) and isinstance(getattr(n, 'value', None), ast.Constant))]
    if len(fns) != 1:
        return ('no_function' if not fns else 'multi_function'), None
    if extra:
        return 'extra_toplevel', None
    name = fns[0].name
    if not passes(code, row['test'], name):
        return 'failed_tests', None
    fn = clean(code, name)
    if rec['kind'] != 'indep':
        orig = clean(row['prompt'] + row['canonical_solution'], row['entry_point'])
        if ast.dump(fn) == ast.dump(orig):
            return 'unchanged', None
    return 'ok', src_of(fn)

def main(files):
    rows = load_rows()
    log, keep = [], []
    for f in files:
        with open(f) as fh:
            for l in fh:
                if not l.strip():
                    continue
                rec = json.loads(l)
                reason, cc = check(rec, rows[rec['task_id']])
                rec = {k: v for k, v in rec.items() if k != 'prompt'}
                rec.update(reason=reason, clean_code=cc)
                log.append(rec)
                if reason == 'ok':
                    keep.append(rec)
    with open('llm_verify_log.jsonl', 'w') as fh:
        fh.writelines(json.dumps(r) + '\n' for r in log)
    with open('llm_launder_dataset.jsonl', 'w') as fh:
        fh.writelines(json.dumps(r) + '\n' for r in keep)
    if not log:
        sys.exit('No records found in input files.')
    df = pd.DataFrame(log)
    t = df.groupby(['split', 'backend', 'model', 'kind']).agg(generated=('reason', 'size'), passed=('reason', lambda s: (s == 'ok').sum()))
    t['pass_rate'] = (t.passed / t.generated).round(3)
    print('== PASS RATES ==\n', t.to_string())
    print('\n== DROP REASONS ==\n', pd.crosstab([df.split, df.kind], df.reason).to_string())
    print(f'\nkept {len(keep)} / {len(log)} -> llm_launder_dataset.jsonl')

if __name__ == '__main__':
    main(sys.argv[1:])
