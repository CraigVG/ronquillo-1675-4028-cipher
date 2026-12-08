#!/usr/bin/env python3
"""Reproduce the literal A+B decryption and the conservative word-count ledger.
Requires Python 3.10+ and NumPy. No network or archive images required.
"""
import argparse, collections, csv, hashlib, io, json, re, unicodedata
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
KEY=json.loads((ROOT/'key.json').read_text())
baseline=(ROOT/'code/frozen_v2.json').read_bytes()
assert hashlib.sha256(baseline).hexdigest()=='847e30d755b347dd0288544fd71eba3e3c1fc4c23ee2fd351ceb8d18cc21c172'
frozen=json.loads(baseline)
assert KEY['layer_A_frozen']=={k:v for k,v in frozen['map'].items() if k not in KEY['layer_B_sibling_attested']}
assert KEY['nulls']==frozen['nulls']
assert set(KEY['rules'])=={'TT','23','20'}
assert 'layer_C_recovered_in_targets' not in KEY
A=dict(KEY['layer_A_frozen']); A['68~']='ño'
B={k:(v['value'],v['witness']) for k,v in KEY['layer_B_sibling_attested'].items()}
NULLS=set(KEY['nulls'])|{'-'}
def norm(s):
    s = unicodedata.normalize('NFD', s.lower())
    s = ''.join(c for c in s if (c.isascii() and c.isalnum()) or c == '̃')
    s = s.replace('ñ', 'ñ').replace('̃', '')
    return s.replace('v', 'u')
def canon(s):
    """stated spelling conventions: h silent, b = u = v, z = c before e i, qu, x = j = g before e i, n = m before p b, y = i, rr = r"""
    s = norm(s).replace('ñ', 'n')
    s = re.sub(r'(?<!c)h', '', s)
    s = re.sub(r'm(?=[pb])', 'n', s)
    s = s.replace('b', 'u')
    s = re.sub(r'z(?=[ei])', 'c', s)
    s = re.sub(r'cu(?=[aeo])', 'qu', s)
    s = s.replace('x', 'j'); s = re.sub(r'g(?=[ei])', 'j', s)
    s = s.replace('y', 'i').replace('rr', 'r').replace('ss', 's')
    return s

def value(t, prev):
    """returns (value, layer, action) ; action 'rep_o'/'rep_e'/'rep_a' modifies the previous value"""
    if t in NULLS: return ('', 'A', None)
    if t == 'TT': return (prev[0] if prev else '~', 'B' if prev else 'X', None)
    if t == '23' and prev and prev[1] in ('go', 'em') : return ('o', 'B', 'drop_a')
    if t == '20' and prev and prev[1] in ('122',): return ('a', 'A', 'drop_o')
    if t in A: return ('ue' if A[t] == 'v.e.' else norm(A[t]), 'A', None)
    if t in B: return (B[t][0], 'B', None)
    if re.fullmatch(r'\.\d+\.', t): return (t.strip('.'), 'A', None)
    return ('~', 'X', None)
def decode(lines):
    stream = []   # (char, lid, pos, token, layer)
    dec_lines = []
    prev = None
    for lid, toks in lines:
        out = []
        for i, t in enumerate(toks):
            v, layer, act = value(t, prev)
            if t in NULLS:
                out.append('·'); continue
            if act and stream:
                # drop the last char of the previous value
                j = len(stream) - 1
                if stream[j][0] in 'ao': stream.pop(j)
                if out and out[-1][-1:] in 'ao': out[-1] = out[-1][:-1]
            if t == 'TT': layer = 'B' if (prev and prev[2] != 'X') else 'X'
            for c in v: stream.append((c, lid, i + 1, t, layer))
            out.append(v if v != '~' else f'[{t}]')
            if t != 'TT': prev = (v, t, layer)
            else: prev = (v, 'TT', layer)
        dec_lines.append((lid, toks, out))
    return stream, dec_lines
def recount(stream,words):
    R = ''; wid = []; wild = []
    for k, (bi, kind, shown, nv, src) in enumerate(words):
        if nv.startswith('='): cv = nv[1:]
        else: cv = canon(nv) if nv != '*' else '*'
        if not cv: cv = '*'
        R += cv; wid += [k] * len(cv); wild += [c == '*' for c in cv]
    # canonical decode stream: canon applied per whole stream, keeping a map back to stream positions
    D_raw = ''.join(c for c, *_ in stream)
    def canon_map(s):
        """canon() of s with, for each output char, the index of a source char"""
        out = []; i = 0
        while i < len(s):
            c = s[i]
            nxt = s[i + 1] if i + 1 < len(s) else ''
            if c == 'h' and not (i and s[i - 1] == 'c'): i += 1; continue
            if c == 'm' and nxt in ('p', 'b'): out.append(('n', i)); i += 1; continue
            if c == 'b': out.append(('u', i)); i += 1; continue
            if c == 'z' and nxt in ('e', 'i'): out.append(('c', i)); i += 1; continue
            if c == 'c' and nxt == 'u' and i + 2 < len(s) and s[i + 2] in 'aeo': out.append(('q', i)); i += 1; continue
            if c == 'x': out.append(('j', i)); i += 1; continue
            if c == 'g' and nxt in ('e', 'i'): out.append(('j', i)); i += 1; continue
            if c == 'y': out.append(('i', i)); i += 1; continue
            if c == 'ñ': out.append(('n', i)); i += 1; continue
            out.append((c, i)); i += 1
        return out
    cm = canon_map(D_raw); D = ''.join(c for c, _ in cm)
    def align(R, D, wild):
        n, m = len(R), len(D)
        d = np.zeros((n + 1, m + 1), dtype=np.int32); d[0, :] = np.arange(m + 1); d[:, 0] = np.arange(n + 1)
        Darr = np.frombuffer(D.encode('latin-1', 'replace'), dtype=np.uint8).astype(np.int32)
        for i in range(1, n + 1):
            sub = (Darr != ord(R[i - 1]) if not wild[i - 1] else np.zeros(m, dtype=bool)).astype(np.int32)
            row = np.minimum(d[i - 1, :-1] + sub, d[i - 1, 1:] + 1)
            ins = 0 if wild[i - 1] else 1
            cur = d[i]; p = cur[0]
            for j in range(1, m + 1):
                v = row[j - 1]; w = p + ins
                if w < v: v = w
                cur[j] = v; p = v
        i, j = n, m; path = []
        while i or j:
            if i and j and d[i, j] == d[i - 1, j - 1] + (0 if (wild[i - 1] or R[i - 1] == D[j - 1]) else 1):
                path.append((i - 1, j - 1)); i -= 1; j -= 1; continue
            if j and i and d[i, j] == d[i, j - 1] + (0 if wild[i - 1] else 1):
                path.append((None, j - 1)); j -= 1; continue
            if i and d[i, j] == d[i - 1, j] + 1:
                path.append((i - 1, None)); i -= 1; continue
            if j: path.append((None, j - 1)); j -= 1; continue
            path.append((i - 1, None)); i -= 1
        return path[::-1], int(d[n, m])
    path, cost = align(R, D, wild)
    got = [[] for _ in words]; extra = [[] for _ in words]; last = None; pend = []
    for ri, dj in path:
        if ri is not None:
            k = wid[ri]
            if dj is not None:
                if pend:
                    (got[k] if (last == k or last is None) else extra[last]).extend(pend); pend = []
                got[k].append(dj)
            last = k
        else: pend.append(dj)
    if pend and last is not None: extra[last] += pend


    rows=[]
    for k, (bi, kind, shown, nv, src) in enumerate(words):
        raw_idx=sorted({cm[j][1] for j in got[k]})
        indexes=range(raw_idx[0],raw_idx[-1]+1) if raw_idx else []
        ko=''.join(D_raw[x] for x in indexes)
        tokens=[]; locations=[]; layers=set(); seen=set()
        for x in indexes:
            c,lid,pos,t,layer=stream[x]
            if (lid,pos) not in seen:
                seen.add((lid,pos)); tokens.append(t); locations.append(f'{lid}:{pos}'); layers.add(layer)
        ex=''.join(D[j] for j in extra[k])
        if kind=='plain':
            ck=canon(ko.replace('francess','franceses')); cw=canon(nv)
            ok=(cw==ck or cw==re.sub(r'que(?=[aio])','qu',ck)) and not ex and 'X' not in layers
            cls='read_'+('B' if 'B' in layers else 'A') if ok else 'MISMATCH'
        else: cls='hole_'+kind
        where=locations[0]+('..'+locations[-1] if len(locations)>1 else '') if locations else ''
        rows.append(dict(n=k+1, block=bi, draft_word=shown, classification=cls, alignment_output=ko,
                         signs=' '.join(tokens), where=where, unassigned_output_after=ex, source_word=src))
    return rows

def read_lines(path):
    return [(m[1],m[2].split()) for l in path.read_text().splitlines() if (m:=re.match(r'(f\d+_L\d+):\s*(.*)',l))]

def render_decryption(lines):
    stream,dec=decode(lines)
    out=['# Literal output of layers A+B only; · = null; [sign] = unread group.']
    for lid,toks,values in dec:
        out += [f'{lid} | '+ ' '.join(toks), f'{lid} > '+ ' '.join(values)]
    return '\n'.join(out)+'\n'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Regenerate mechanical outputs instead of verifying them')
    args=parser.parse_args()
    words=[(int(r['block']),r['kind'],r['word'],r['pattern'],int(r['source_word']))
           for r in csv.DictReader((ROOT/'code/word_template.tsv').open(),delimiter='\t')]
    # Recount only the A+B stream; no layer C values are loaded.
    primary=read_lines(ROOT/'transcription.txt')
    sure=read_lines(ROOT/'code/transcription_sure_only.txt')
    results={}
    for name,lines in [('primary',primary),('sure_only',sure)]:
        rows=recount(decode(lines)[0],words)
        c=collections.Counter(r['classification'] for r in rows)
        read=c['read_A']+c['read_B']
        results[name]=dict(cipher_words=len(rows),read_A=c['read_A'],read_B=c['read_B'],read_AB=read,
                           percent=round(read/len(rows)*100,2),unread=len(rows)-read,
                           classes=dict(sorted(c.items())))
        if name=='primary':
            ledger=io.StringIO(); writer=csv.DictWriter(ledger,fieldnames=rows[0].keys(),delimiter='\t',lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
            outputs={'words.tsv':ledger.getvalue(),'decryption.txt':render_decryption(lines)}
    outputs['count.json']=json.dumps(results,ensure_ascii=False,indent=2)+'\n'
    for filename,content in outputs.items():
        file=ROOT/filename
        if args.write: file.write_text(content)
        elif file.read_text()!=content: raise SystemExit(f'FAIL: {filename} differs from replay')
    print(json.dumps(results,ensure_ascii=False,indent=2))
    if not args.write:
        # The edited Spanish reading must contain the exact counted words in sequence,
        # with one identical sign-bearing marker for each excluded word in both languages.
        ledger=list(csv.DictReader((ROOT/'words.tsv').open(),delimiter='\t'))
        marker=lambda r: f'[... H{int(r["n"]):04}: {r["signs"] or "∅"}]'
        def sections(filename):
            text=(ROOT/filename).read_text()
            return {int(m[1]):m[2] for m in re.finditer(r'^## Cipher Block (\d+)[^\n]*\n(.*?)(?=^## |\Z)',text,re.M|re.S)}
        es=sections('reading_es.md'); en=sections('translation_en.md')
        pat=re.compile(r'\[\.\.\. H\d{4}:[^\]]*\]|V\.E\.|\d[\d.,]*\d|\d|[^\W\d_]+',re.U)
        for block in sorted({int(r['block']) for r in ledger}):
            part=[r for r in ledger if int(r['block'])==block]
            expected_words=[r['draft_word'] if r['classification'] in ('read_A','read_B') else marker(r) for r in part]
            if pat.findall(es[block])!=expected_words:
                raise SystemExit(f'FAIL: Spanish block {block} differs from word ledger')
            expected_holes=[marker(r) for r in part if r['classification'] not in ('read_A','read_B')]
            found=re.findall(r'\[\.\.\. H\d{4}:[^\]]*\]',en[block])
            if sorted(found)!=sorted(expected_holes):
                raise SystemExit(f'FAIL: English block {block} hole list differs from Spanish')
        print('PASS: literal decryption, word ledger, both counts, and Spanish cipher words, and bilingual sign-bearing hole markers match')
if __name__=='__main__': main()
