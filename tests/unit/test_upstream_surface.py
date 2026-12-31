"""Check the installed ASR APIs by binding arguments without calling them."""

import ast
import platform
import subprocess
import sys
from collections.abc import Callable
from importlib.util import find_spec
from inspect import Signature, signature
from pathlib import Path

import pytest

_MLX_RUNTIME_AVAILABLE = sys.platform == "darwin" and platform.machine() == "arm64"


def test_funasr_automodel_call_signatures() -> None:
    from funasr import AutoModel

    # FunASREngine.load passes these options to AutoModel.
    signature(AutoModel).bind(
        model="model-id",
        vad_model="fsmn-vad",
        vad_kwargs={"max_single_segment_time": 30000},
        punc_model="ct-punc",
        device="cpu",
        disable_update=True,
        log_level="ERROR",
        spk_model="cam++",
    )
    # FunASREngine.transcribe_file calls generate on the loaded instance.
    signature(AutoModel.generate).bind(
        None,
        input="audio.wav",
        cache={},
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )


def test_seaco_timestamp_call_signature() -> None:
    from funasr.models.seaco_paraformer import model as seaco_model

    # SEACO passes three positional arguments and a VAD offset.
    signature(seaco_model.ts_prediction_lfr6_standard).bind(None, None, [], vad_offset=0)


def _module_file(module: str) -> Path:
    # find_spec on the top-level name locates the package without executing it,
    # so this works where the native MLX library cannot load (Linux CI).
    spec = find_spec(module.split(".")[0])
    assert spec is not None and spec.origin is not None, module
    path = Path(spec.origin).parent.joinpath(*module.split(".")[1:])
    return path / "__init__.py" if path.is_dir() else path.with_suffix(".py")


def test_qwen_language_codes_match_installed_mlx_audio() -> None:
    from src.core.model_registry import _QWEN3_LANGUAGE_NAMES

    path = _module_file("mlx_audio.stt.models.qwen3_asr.qwen3_asr")
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_LANGUAGE_CODES" for target in node.targets
        ):
            assert ast.literal_eval(node.value) == _QWEN3_LANGUAGE_NAMES
            return
    pytest.fail(f"{path} no longer defines _LANGUAGE_CODES")


def _resolve_import(module: str, node: ast.ImportFrom) -> str:
    if node.level == 0:
        return node.module or ""
    package = module if _module_file(module).name == "__init__.py" else module.rpartition(".")[0]
    for _ in range(node.level - 1):
        package = package.rpartition(".")[0]
    return f"{package}.{node.module}" if node.module else package


def _find_definition(module: str, name: str) -> ast.FunctionDef | ast.ClassDef:
    tree = ast.parse(_module_file(module).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == name:
            return node
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return _find_definition(_resolve_import(module, node), alias.name)
    raise AssertionError(f"{module} no longer defines or re-exports {name}")


def _static_signature(module: str, qualname: str) -> Signature:
    """Build a signature from upstream source text without importing the module."""
    owner, _, method = qualname.partition(".")
    node = _find_definition(module, owner)
    if method:
        assert isinstance(node, ast.ClassDef), qualname
        matches = [
            item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == method
        ]
        assert matches, f"{module}.{qualname} is missing"
        node = matches[0]
    assert isinstance(node, ast.FunctionDef), qualname
    args = node.args
    stub_args = ast.arguments(
        posonlyargs=args.posonlyargs,
        args=args.args,
        vararg=args.vararg,
        kwonlyargs=args.kwonlyargs,
        kw_defaults=[None if d is None else ast.Constant(None) for d in args.kw_defaults],
        kwarg=args.kwarg,
        defaults=[ast.Constant(None) for _ in args.defaults],
    )
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg):
        if arg is not None:
            arg.annotation = None
    stub = ast.FunctionDef(
        name="stub",
        args=stub_args,
        body=[ast.Pass()],
        decorator_list=[],
        returns=None,
        type_params=[],
    )
    namespace: dict[str, Callable[..., None]] = {}
    exec(compile(ast.fix_missing_locations(ast.Module([stub], [])), qualname, "exec"), namespace)
    return signature(namespace["stub"])


def test_mlx_call_signatures_from_source() -> None:
    # Runs on every platform, so Linux CI sees upstream renames and signature drift.
    _check_mlx_call_signatures(_static_signature)


@pytest.mark.skipif(
    not _MLX_RUNTIME_AVAILABLE,
    reason="Mac-only lane: the MLX native runtime loads only on Apple Silicon",
)
def test_mlx_call_signatures() -> None:
    # A failed native MLX import can abort Python when retried after test collection.
    result = subprocess.run([sys.executable, __file__], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr or result.stdout


def _imported_signature(module: str, qualname: str) -> Signature:
    target: object = __import__(module, fromlist=["_"])
    for part in qualname.split("."):
        target = getattr(target, part)
    assert callable(target), f"{module}.{qualname}"
    return signature(target)


def _check_mlx_call_signatures(
    lookup: Callable[[str, str], Signature] = _imported_signature,
) -> None:
    load_stt = lookup("mlx_audio.stt", "load")
    generate_transcription = lookup("mlx_audio.stt.generate", "generate_transcription")
    aligner_generate = lookup("mlx_audio.stt.models.qwen3_forced_aligner", "Model.generate")
    moss_generate = lookup("mlx_audio.stt.models.moss_transcribe_diarize", "Model.generate")
    load_model = lookup("mlx_audio.stt.utils", "load_model")
    load_vad = lookup("mlx_audio.vad", "load")
    sortformer_generate = lookup("mlx_audio.vad.models.sortformer", "Model.generate")

    # The MLX engine passes the model ID positionally and forwards pinned revisions.
    loader_signature = load_model
    loader_signature.bind("model-id")
    loader_signature.bind("model-id", revision="revision")

    # The chunked MLX path passes these wrapper parameters.
    generation_signature = generate_transcription
    assert {"model", "audio", "output_path", "format", "verbose"} <= (
        generation_signature.parameters.keys()
    )
    generation_signature.bind(
        model=None,
        audio="audio.wav",
        output_path="transcript",
        format="txt",
        verbose=False,
        language="English",
    )
    moss_options = {"prompt": "English prompt", "max_tokens": 32768,
                    "temperature": 0.0, "prefill_step_size": 4096}
    generation_signature.bind(
        model=None, audio="audio.wav", output_path="transcript", format="json",
        verbose=False, **moss_options,
    )
    # The wrapper filters kwargs against the model signature before forwarding.
    assert moss_options.keys() <= moss_generate.parameters.keys()
    moss_generate.bind(None, "audio.wav", verbose=False, **moss_options)

    # src/core/mlx_qwen_forced_aligner.py:23-25 passes the model ID positionally.
    load_stt.bind("model-id")
    # src/core/mlx_qwen_forced_aligner.py:61-65 passes audio, text, and language.
    aligner_signature = aligner_generate
    assert {"text", "language"} <= aligner_signature.parameters.keys()
    aligner_signature.bind(None, "audio.wav", text="text", language="English")

    # src/core/mlx_sortformer_diarizer.py:24-26 passes the model ID positionally.
    load_vad.bind("model-id")
    # src/core/mlx_sortformer_diarizer.py:55-61 passes audio and diarization options.
    sortformer_generate.bind(
        None,
        "audio.wav",
        threshold=0.35,
        min_duration=0.2,
        merge_gap=0.3,
        verbose=False,
    )


if __name__ == "__main__":
    _check_mlx_call_signatures()


def test_cohere_reports_unaligned_words_on_stt_output() -> None:
    # src/adapters/cohere_output.py treats a missing unaligned_words field as "all aligned".
    # Fail here if mlx-audio renames or drops the field, so that guard cannot silently stop working.
    stt_output = _find_definition("mlx_audio.stt.models.base", "STTOutput")
    assert isinstance(stt_output, ast.ClassDef)
    fields = {
        node.target.id for node in stt_output.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    }
    assert "unaligned_words" in fields
    cohere = ast.parse(
        _module_file("mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2").read_text(encoding="utf-8")
    )
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "STTOutput"
        and any(keyword.arg == "unaligned_words" for keyword in node.keywords)
        for node in ast.walk(cohere)
    )
