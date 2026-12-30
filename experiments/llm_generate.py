"""Step 4a: generate RAW LLM outputs (resumable, .env multi-key batch rotation). Stdlib only."""
import argparse, ast, gzip, json, os, random, sys, time, urllib.error, urllib.request

HE_URL = 'https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz'
PROMPTS = {
    'shallow': ('shallow_v1', "Rewrite this Python function to evade text/token plagiarism checkers: rename identifiers, change loop/branch idioms, reorder independent statements. Keep the exact same core algorithm and behavior. Keep parameter order. Return ONLY the complete function in one ```python block.\n\n{code}"),
    'deep': ('deep_v1', "Rewrite this Python function using a fundamentally different algorithm or data structure while keeping identical behavior and parameter order. Return ONLY the complete function in one ```python block.\n\n{code}"),
    'indep': ('indep_v1', "Complete the following Python function. Return ONLY the complete function (signature and body) in one ```python block, with no explanation.\n\n{code}"),
}


def load_dotenv(path='.env'):
    """Load KEY=VALUE pairs from .env into os.environ without external dependencies."""
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def load_rows(path='HumanEval.jsonl.gz'):
    if not os.path.exists(path):
        urllib.request.urlretrieve(HE_URL, path)
    return {r['task_id']: r for r in map(json.loads, gzip.open(path, 'rt'))}


def select_tasks(rows, n, seed, min_stmts, ids=None):
    def ok(r):
        try:
            fns = [x for x in ast.parse(r['prompt'] + r['canonical_solution']).body if isinstance(x, ast.FunctionDef)]
        except SyntaxError:
            return False
        body = [s for s in fns[0].body if not (isinstance(s, ast.Expr) and isinstance(getattr(s, 'value', None), ast.Constant))] if fns else []
        return len(fns) == 1 and len(body) >= min_stmts
    if ids:
        chosen = sorted(f'HumanEval/{i}' for i in ids)
    else:
        pool = sorted((t for t, r in rows.items() if ok(r)), key=lambda t: int(t.split('/')[1]))
        chosen = sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda t: int(t.split('/')[1]))
    return {'dev': chosen[0::2], 'test': chosen[1::2]}


def _post(url, body, headers, timeout=180):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_key_for_batch(batch_num, direct_key=''):
    if direct_key:
        return direct_key.strip()
    numbered = os.environ.get(f'GEMINI_API_KEY_{batch_num}', '').strip()
    if numbered:
        return numbered
    fallback = os.environ.get('GEMINI_API_KEY', '').strip()
    if fallback:
        return fallback
    sys.exit(f"Missing API key for batch {batch_num}: set GEMINI_API_KEY_{batch_num} (or GEMINI_API_KEY) in .env")


def call_ollama(a, prompt, _):
    j = _post(a.host + '/api/generate', {'model': a.model, 'prompt': prompt, 'stream': False,
                                          'options': {'temperature': a.temperature}}, {}, 600)
    return j['response']


def call_gemini(a, prompt, key):
    j = _post(f'https://generativelanguage.googleapis.com/v1beta/models/{a.model}:generateContent',
              {'contents': [{'parts': [{'text': prompt}]}], 'generationConfig': {'temperature': a.temperature}},
              {'x-goog-api-key': key}, 120)
    cands = j.get('candidates') or []
    if not cands or 'content' not in cands[0]:
        raise RuntimeError(f"Empty/blocked candidate: {j.get('promptFeedback', cands)}")
    return ''.join(p.get('text', '') for p in cands[0]['content'].get('parts', []))


def run_batch(a, rows, jobs, done, batch_num, out_path):
    key = get_key_for_batch(batch_num, a.api_key) if a.backend == 'gemini' else ''
    min_gap = (60.0 / a.rpm) if a.backend == 'gemini' else 0.0
    last_call = 0.0
    written = 0

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"=== Starting Batch {batch_num} -> {out_path} (key=GEMINI_API_KEY_{batch_num}) ===")
    with open(out_path, 'a', encoding='utf-8') as out:
        for i, (t, kind, s) in enumerate(jobs, 1):
            if (t, kind, s) in done:
                continue
            if a.batch_size and written >= a.batch_size:
                print(f"Batch {batch_num} complete ({written} items). Total done: {len(done)}/{len(jobs)}")
                return False  # more batches may be needed

            r = rows[t]
            pid, tpl = PROMPTS[kind]
            code = r['prompt'] if kind == 'indep' else r['prompt'] + r['canonical_solution']
            prompt = tpl.format(code=code)

            for attempt in range(6):
                wait = min_gap - (time.monotonic() - last_call)
                if wait > 0:
                    time.sleep(wait)
                last_call = time.monotonic()
                try:
                    resp = call_ollama(a, prompt, None) if a.backend == 'ollama' else call_gemini(a, prompt, key)
                    break
                except urllib.error.HTTPError as e:
                    err_body = e.read().decode('utf-8', 'ignore')[:180]
                    if e.code == 429 and 'PerDay' in err_body:
                        print(f"Batch {batch_num} hit PerDay quota after {written} items -> rotating to next batch/key.")
                        return False
                    if e.code in (429, 500, 503):
                        retry_after = float(e.headers.get('Retry-After', 0))
                        backoff = max(retry_after, min(90.0, 10.0 * (2 ** attempt)))
                        print(f"HTTP {e.code} {t} {kind} -> sleep {backoff:.0f}s ({err_body})")
                        time.sleep(backoff)
                        continue
                    raise
                except Exception as e:
                    print(f"retry {t} {kind}: {repr(e)[:100]}")
                    time.sleep(5)
            else:
                print(f"FAILED {t} {kind}")
                continue

            out.write(json.dumps({'task_id': t, 'split': a.split, 'kind': kind, 'sample': s, 'batch': batch_num,
                                  'backend': a.backend, 'model': a.model, 'temperature': a.temperature,
                                  'prompt_id': pid, 'prompt': prompt, 'response': resp,
                                  'ts': time.strftime('%Y-%m-%dT%H:%M:%S')}) + '\n')
            out.flush()
            done.add((t, kind, s))
            written += 1
            print(f"[Batch {batch_num} | {len(done)}/{len(jobs)}] {t} {kind}")

    return len(done) >= len(jobs)


def generate(a):
    load_dotenv(a.env_file)
    rows = load_rows()
    ids = [int(x) for x in a.task_ids.split(',')] if a.task_ids else None
    split_ids = select_tasks(rows, a.n_tasks, a.seed, a.min_stmts, ids)
    with open('tasks.json', 'w', encoding='utf-8') as f:
        json.dump(split_ids, f, indent=1)

    jobs = [(t, k, s) for t in split_ids[a.split] for k in a.kinds.split(',') for s in range(a.samples)]

    # Collect completed items from any existing batch files matching out_prefix + explicit --resume-from
    done = set()
    scan_files = [x.strip() for x in a.resume_from.split(',') if x.strip()] if a.resume_from else []
    for b in range(1, a.num_batches + 1):
        scan_files.append(f"{a.out_prefix}_b{b}.jsonl")
    if a.out:
        scan_files.append(a.out)

    for rf in dict.fromkeys(scan_files):
        if os.path.exists(rf):
            with open(rf, encoding='utf-8') as f:
                for l in f:
                    if l.strip():
                        d = json.loads(l)
                        done.add((d['task_id'], d['kind'], d['sample']))

    if len(done) >= len(jobs):
        print(f"All {len(jobs)} jobs already completed across existing files.")
        return

    # Single explicit file mode vs multi-batch auto-rotation mode
    if a.out:
        run_batch(a, rows, jobs, done, a.start_batch, a.out)
    else:
        for b in range(a.start_batch, a.num_batches + 1):
            batch_file = f"{a.out_prefix}_b{b}.jsonl"
            all_done = run_batch(a, rows, jobs, done, b, batch_file)
            if all_done:
                print(f"All {len(jobs)} items finished by Batch {b}!")
                break


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['ollama', 'gemini'], required=True)
    p.add_argument('--model', default='')
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--n-tasks', type=int, default=70)
    p.add_argument('--min-stmts', type=int, default=3)
    p.add_argument('--task-ids', default='')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--samples', type=int, default=1)
    p.add_argument('--kinds', default='shallow,deep,indep')
    p.add_argument('--temperature', type=float, default=0.4)
    p.add_argument('--rpm', type=float, default=4.0)
    p.add_argument('--env-file', default='.env', help='Path to .env file holding GEMINI_API_KEY_1..N')
    p.add_argument('--num-batches', type=int, default=10, help='Total batches/keys (GEMINI_API_KEY_1..N)')
    p.add_argument('--start-batch', type=int, default=1, help='Batch number to start from')
    p.add_argument('--batch-size', type=int, default=15, help='Max new items per batch/key (0 = until quota/done)')
    p.add_argument('--out-prefix', default='raw_test', help='Creates <out-prefix>_b1.jsonl .. _bN.jsonl')
    p.add_argument('--out', default='', help='Optional single output file instead of _b1.._bN')
    p.add_argument('--api-key', default='', help='Optional direct API key override')
    p.add_argument('--resume-from', default='', help='Extra prior JSONL files to skip')
    p.add_argument('--host', default='http://localhost:11434')
    p.add_argument('--list-models', action='store_true')
    a = p.parse_args()

    load_dotenv(a.env_file)
    if a.list_models:
        key = get_key_for_batch(a.start_batch, a.api_key)
        req = urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models',
                                     headers={'x-goog-api-key': key})
        for m in json.load(urllib.request.urlopen(req))['models']:
            if 'generateContent' in m.get('supportedGenerationMethods', []):
                print(m['name'].split('/')[-1])
        sys.exit()
    if not a.model:
        sys.exit('--model is required')
    generate(a)
