"""Snapshot and observe the existing production pipeline; no replacement algorithms."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import uuid
import zipfile

from config import INPUTS, OUTPUTS, ROOT, Settings

HISTORIES = {
    'sample_auto': 'outputs/acceptance/report.json',
    'sample_forced2': 'outputs/acceptance/report.json',
    'dialogue_auto': 'outputs/second_run/auto/report.json',
    'dialogue_forced2': 'outputs/second_run/forced2/report.json',
    'fixes': 'outputs/bugfix/replay_result.json',
    'context': 'outputs/context_comparison/manifest.json',
    'vad': 'outputs/vad_comparison/manifest.json',
    'reference_revision': 'outputs/context_comparison/evaluation_revision_20261121.json',
}
REFERENCE = OUTPUTS / 'second_acceptance/human_reference_20261119.json'
CASES = [('sample_auto', 'sample_ru.mp3', None), ('sample_forced2', 'sample_ru.mp3', 2),
         ('dialogue_auto', 'dialogue_60s.wav', None), ('dialogue_forced2', 'dialogue_60s.wav', 2)]


def clean(text):
    token = os.getenv('HF_TOKEN')
    return str(text).replace(token, '[hidden]') if token else str(text)


def save(path, value):
    from src.transcription import json_evidence
    Path(path).write_text(clean(json.dumps(json_evidence(value), ensure_ascii=False, indent=2, allow_nan=False)), encoding='utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def observe_worker(stage, audio, settings_path, result_path, device):
    """Execute src.worker unchanged; attach observation to library calls only."""
    evidence = {'stage': stage, 'requested_device': device, 'started_utc': now(), 'completed': False}
    if device != 'cuda':
        raise RuntimeError('This validation requires explicit CUDA.')
    try:
        if stage == 'diarization':
            import torch
            from pyannote.audio import Pipeline
            original = Pipeline.from_pretrained

            def load(*args, **kwargs):
                model = original(*args, **kwargs)
                for name, network in [('segmentation', model._segmentation.model), ('embedding', model._embedding.model_)]:
                    entry = {'forward_calls': 0, 'parameter_devices': [], 'output_devices': []}
                    evidence[name] = entry

                    def hook(network, inputs, output, entry=entry):
                        entry['forward_calls'] += 1
                        entry['parameter_devices'] = sorted({str(p.device) for p in network.parameters()})
                        def tensors(x):
                            if torch.is_tensor(x):
                                return [x]
                            if isinstance(x, dict):
                                return [t for v in x.values() for t in tensors(v)]
                            if isinstance(x, (list, tuple)):
                                return [t for v in x for t in tensors(v)]
                            return []
                        entry['output_devices'] = sorted(set(entry['output_devices']) | {str(t.device) for t in tensors(output)})
                    network.register_forward_hook(hook)
                evidence.update(torch_version=torch.__version__, cuda_build=torch.version.cuda,
                                gpu=torch.cuda.get_device_name(0))
                return model
            Pipeline.from_pretrained = staticmethod(load)
        else:
            from src.runtime import configure_cuda_dlls
            configure_cuda_dlls()
            import faster_whisper
            original = faster_whisper.WhisperModel

            class ObservedWhisper(original):
                def transcribe(self, *args, **kwargs):
                    evidence.update(actual_device=self.model.device, actual_compute_type=self.model.compute_type,
                                    kwargs=kwargs)
                    generator, info = super().transcribe(*args, **kwargs)
                    evidence['info'] = asdict(info)
                    def consume():
                        for segment in generator:
                            yield segment
                        evidence['generator_fully_consumed'] = True
                    return consume(), info
            faster_whisper.WhisperModel = ObservedWhisper
        sys.argv = ['src.worker', stage, audio, settings_path, result_path, device]
        runpy.run_module('src.worker', run_name='__main__')
        evidence['completed'] = True
    finally:
        evidence['finished_utc'] = now()
        save(Path(result_path).with_suffix('.evidence.json'), evidence)


def snapshot(folder):
    files = sorted({*ROOT.glob('*.py'), *(ROOT / 'src').glob('*.py'), *(ROOT / 'tests').glob('*.py'),
                    ROOT / 'requirements.txt', ROOT / 'requirements-core.txt', ROOT / 'pytest.ini'})
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in files}
    with zipfile.ZipFile(folder / 'source_snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT))
    critical = dict(hashes)
    critical.update({(str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.resolve())): sha(p) for p in
                     [INPUTS / 'sample_ru.mp3', INPUTS / 'dialogue_60s.wav', REFERENCE]})
    history = {key: {'path': value, 'exists': (OUTPUTS / value.removeprefix('outputs/')).is_file(),
                    'sha256': sha(OUTPUTS / value.removeprefix('outputs/')) if (OUTPUTS / value.removeprefix('outputs/')).is_file() else None}
               for key, value in HISTORIES.items()}
    packages = ('torch', 'torchaudio', 'pyannote.audio', 'faster-whisper', 'ctranslate2', 'av',
                'numpy', 'soundfile', 'python-docx', 'streamlit')
    import torch
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True, check=False)
    cache = Path(os.environ['HF_HOME']) / 'hub'
    models = []
    for name in ('models--Systran--faster-whisper-small', 'models--pyannote--speaker-diarization-community-1'):
        for p in sorted((cache / name / 'snapshots').glob('*')):
            models.append({'repository': name, 'snapshot': p.name, 'path': str(p),
                           'files': [{'name': str(f.relative_to(p)), 'bytes': f.stat().st_size}
                                     for f in sorted(p.rglob('*')) if f.is_file()]})
    manifest = dict(start_utc=now(), timezone='Europe/Moscow', python=sys.executable, python_version=sys.version,
        versions={p: importlib.metadata.version(p) for p in packages}, torch_cuda_build=torch.version.cuda,
        gpu_query={'exit_code':gpu.returncode, 'stdout':gpu.stdout.strip()}, git_repository_present=(ROOT / '.git').exists(),
        source_files=list(hashes), critical_hashes_before=critical, historical_results=history,
        environment_paths={key:os.getenv(key) for key in ('HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE',
            'TRANSFORMERS_CACHE','TORCH_HOME','TEMP','TMP','TMPDIR','PIP_CACHE_DIR','UV_CACHE_DIR')},
        hf_token_present=bool(os.getenv('HF_TOKEN')), model_snapshots=models,
        control_settings={name:Settings(model='small',language='ru',device='cuda',num_speakers=count,
            vad_filter=True,condition_on_previous_text=False,beam_size=5).to_dict() for name,_,count in CASES},
        cases={}, completed=False, quality_accepted=False)
    save(folder / 'manifest.json', manifest)
    return manifest


def inspect_result(dialogue, paths, archive):
    from docx import Document
    from src.document_export import plain_text
    from src.models import Dialogue
    saved = Dialogue.from_dict(read(paths['json']))
    trans = read(archive / 'transcription_cuda.json')
    de = read(archive / 'diarization_cuda.evidence.json')
    te = read(archive / 'transcription_cuda.evidence.json')
    compact = lambda s: ''.join(s.split())
    expected_text = compact(''.join(s['text'] for s in trans['segments']))
    output_text = compact(''.join(s.text for s in saved.segments))
    result = dict(speakers=len(saved.speakers), regular=len(saved.diarization),exclusive=len(saved.exclusive_diarization),
        segments=len(saved.segments),words=sum(len(s.words) for s in saved.segments),
        unknown_segments=sum(s.speaker is None for s in saved.segments),
        uncertain_segments=sum(s.uncertain for s in saved.segments),overlaps=len(saved.overlaps),
        full_cleaned_asr_text_preserved=expected_text==output_text,
        json_roundtrip=saved.to_dict()==dialogue.to_dict(),txt_matches_json=paths['txt'].read_text(encoding='utf-8')==plain_text(saved),
        docx_matches_txt='\n'.join(p.text for p in Document(paths['docx']).paragraphs)=='\n'.join(plain_text(saved).splitlines()),
        pyannote_cuda_forward=all(de.get(k,{}).get('forward_calls',0)>0 and de[k]['output_devices']
            and all(d.startswith('cuda') for d in de[k]['output_devices']+de[k]['parameter_devices'])
            for k in ('segmentation','embedding')),
        whisper_cuda_fp16=te.get('actual_device')=='cuda' and te.get('actual_compute_type')=='float16'
            and te.get('generator_fully_consumed',False),
        diagnostics=saved.metadata, exports={key:{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for key,p in paths.items()},
        reference_metrics={'WER':None,'CER':None,'DER':None},manual_listening_performed=False)
    required=('full_cleaned_asr_text_preserved','json_roundtrip','txt_matches_json','docx_matches_txt',
              'pyannote_cuda_forward','whisper_cuda_fp16')
    result['technical_checks_passed']=all(result[k] for k in required)
    return result


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--observe-worker':
        observe_worker(*sys.argv[2:])
        return 0
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--reuse-diarization',type=Path,help='Completed first-case archive after observer failure; validated against settings and WAV.')
    args=parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
    if args.resume:
        folder=args.resume.resolve()
        if folder.parent!=OUTPUTS.resolve() or not folder.name.startswith('baseline_'):
            raise ValueError('Resume must be an existing baseline directory under outputs.')
        manifest=read(folder/'manifest.json')
        if manifest['completed']:
            raise ValueError('Baseline already completed; do not rerun it.')
        for file,value in manifest['critical_hashes_before'].items():
            if sha(ROOT/file)!=value:
                if file!='baseline_regression.py': raise ValueError('Snapshot no longer matches: '+file)
                active=sha(ROOT/file)
                if manifest.get('active_diagnostic_sha256')!=active:
                    revision=folder/('diagnostic_revision_'+uuid.uuid4().hex+'.py')
                    shutil.copy2(ROOT/file,revision)
                    manifest.setdefault('diagnostic_revisions',[]).append({'time_utc':now(),'sha256':active,
                        'copy':str(revision),'reason':'Fix observer serialization of native VAD infinity; production unchanged.'})
                manifest['active_diagnostic_sha256']=active
    else:
        folder=OUTPUTS/('baseline_'+datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid.uuid4().hex)
        folder.mkdir(parents=True, exist_ok=False)
        manifest=snapshot(folder)
    print('BASELINE:',folder,flush=True)
    if not args.run:
        print('Snapshot saved; no pipeline executed. Add --run or resume with --run.',flush=True)
        return 0
    import src.pipeline as pipeline
    original_run=subprocess.run
    original_prepare=pipeline.prepare_audio
    current={}
    def observed_subprocess(command,*call_args,**kwargs):
        if isinstance(command,list) and command[1:3]==['-m','src.worker']:
            stage=command[3]
            current['processing_archive']=str(Path(command[5]).parent)
            if args.reuse_diarization and current['case']=='sample_auto' and stage=='diarization':
                reuse=args.reuse_diarization.resolve()
                old_settings=read(reuse/'settings.json')
                if old_settings!=read(command[5]) or sha(current['folder']/'prepared.wav')!=sha(Path(manifest['cases']['sample_auto']['latest_report']).parent/'prepared.wav'):
                    raise ValueError('Refusing reuse: input WAV or settings changed.')
                evidence=read(reuse/'diarization_cuda.evidence.json')
                if not evidence['completed']:raise ValueError('Prior diarization did not complete.')
                shutil.copy2(reuse/'diarization_cuda.json',command[6])
                shutil.copy2(reuse/'diarization_cuda.evidence.json',Path(command[6]).with_suffix('.evidence.json'))
                current['stages'][stage]={'reused_completed_cuda_stage':True,'original_archive':str(reuse),
                                         'seconds':None,'exit_code':0}
                return subprocess.CompletedProcess(command,0,b'',b'')
            command=[command[0],'-B',str(Path(__file__).resolve()),'--observe-worker',*command[3:]]
            started=time.perf_counter()
            result=original_run(command,*call_args,**kwargs)
            current['stages'][stage]={'seconds':time.perf_counter()-started,'exit_code':result.returncode}
            (current['folder']/(stage+'.log')).write_text(clean(((result.stdout or b"") + (result.stderr or b"")).decode('utf-8',errors='replace')),encoding='utf-8')
            return result
        return original_run(command,*call_args,**kwargs)
    def prepared(*args,**kwargs):
        path,duration=original_prepare(*args,**kwargs)
        retained=current['folder']/'prepared.wav'
        shutil.copy2(path,retained)
        current['prepared_audio']={'path':str(retained),'duration':duration,'sha256':sha(retained)}
        return path,duration
    try:
        subprocess.run=observed_subprocess
        pipeline.prepare_audio=prepared
        for name,filename,count in CASES:
            if manifest['cases'].get(name,{}).get('completed'):
                print('REUSE completed:',name,flush=True)
                continue
            case_folder=folder/(name+'_'+uuid.uuid4().hex)
            case_folder.mkdir()
            current.clear();current.update(folder=case_folder,case=name,stages={},events=[])
            result={'started_utc':now(),'source':filename,'completed':False,'quality_accepted':False}
            started=time.perf_counter()
            try:
                def progress(percent,message):
                    current['events'].append({'percent':percent,'message':message})
                    print(name,percent,message,flush=True)
                dialogue,paths=pipeline.process_recording(INPUTS/filename,Settings(**manifest['control_settings'][name]),progress)
                archive=Path(dialogue.metadata['processing_artifacts'])
                result.update(completed=True,processing_archive=str(archive),
                    checks=inspect_result(dialogue,paths,archive))
            except Exception as exc:
                result.update(error=clean(f'{type(exc).__name__}: {exc}'),error_type=type(exc).__name__)
            result.update(seconds=time.perf_counter()-started,stages=current['stages'],events=current['events'],
                          prepared_audio=current.get('prepared_audio'),processing_archive=current.get('processing_archive'))
            save(case_folder/'report.json',result)
            old=manifest['cases'].get(name,{})
            manifest['cases'][name]={'completed':result['completed'],'latest_report':str(case_folder/'report.json'),
                'attempts':old.get('attempts',[])+[str(case_folder/'report.json')]}
            save(folder/'manifest.json',manifest)
            if not result['completed'] or not result['checks']['technical_checks_passed']:
                raise RuntimeError('Case incomplete or failed checks: '+str(case_folder/'report.json'))
        manifest['completed']=True
    except Exception as exc:
        manifest['last_error']=clean(f'{type(exc).__name__}: {exc}')
        print(manifest['last_error'],flush=True)
    finally:
        subprocess.run=original_run
        pipeline.prepare_audio=original_prepare
        manifest['critical_hashes_after']={file:sha(ROOT/file) for file in manifest['critical_hashes_before']}
        manifest['critical_files_unchanged']=manifest['critical_hashes_after']==manifest['critical_hashes_before']
        manifest['production_and_inputs_unchanged']=all(value==manifest['critical_hashes_after'][file]
            for file,value in manifest['critical_hashes_before'].items() if file!='baseline_regression.py')
        manifest['historical_files_unchanged']=all(not item['exists'] or sha(OUTPUTS / item['path'].removeprefix('outputs/'))==item['sha256']
            for item in manifest['historical_results'].values())
        manifest['finished_utc']=now()
        save(folder/'manifest.json',manifest)
    return 0 if manifest['completed'] and manifest['production_and_inputs_unchanged'] and manifest['historical_files_unchanged'] else 1


if __name__=='__main__':
    sys.exit(main())
