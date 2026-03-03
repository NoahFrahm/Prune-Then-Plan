import os
import torch

if hasattr(torch, "compiler") and not hasattr(torch.compiler, "is_compiling"):
    torch.compiler.is_compiling = lambda: False

from typing import Any, Optional
import threading
from models.Qwen.Qwen_server_wrapper import ServerMixin, host_model

DISK = "./downloaded_models"

os.environ["HF_HOME"] = DISK
os.environ["TORCH_HOME"] = f"{DISK}/torch"

from qwen_vl_utils import process_vision_info
from transformers import (
    Qwen3VLMoeForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
    AutoTokenizer,
    AutoConfig,
)

MAX_TOKENS = 1024
server_lock = threading.Lock()

class Qwen_VL:
    """Qwen Vision Language model"""

    def __init__(
        self,
        name: str,
        device: Optional[Any] = None,
    ) -> None:
        print(f"Loading - {name}")

        if device is None:
            device = torch.device("cuda") if torch.cuda.is_available() else "cpu"

        self.device = device
        if "Qwen/Qwen3-VL" in name:
            model_cls = Qwen3VLMoeForConditionalGeneration
        else:
            model_cls = Qwen2_5_VLForConditionalGeneration
        self.model = model_cls.from_pretrained(
            name,
            dtype=torch.bfloat16,
            # attn_implementation="flash_attention_2",
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(name, use_fast=True)
        self.tokenizer = AutoTokenizer.from_pretrained(name)


class Qwen_VL_Server(ServerMixin, Qwen_VL):
    def _single_token_id(self, tokenizer, s: str):
        """Return an ID that is a single token for s, trying 's' then ' s'."""
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            return ids[0]
        ids_ws = tokenizer(" " + s, add_special_tokens=False)["input_ids"]
        if len(ids_ws) == 1:
            return ids_ws[0]
        raise ValueError(
            f"Label '{s}' is not a single token; try 'A.' style labels instead."
        )

    def process_payload(self, payload: dict, endpoint: str) -> dict:
        with server_lock:
            if endpoint not in ENDPOINTS:
                return {"error": f"Unknown endpoint {endpoint}"}
            cfg = ENDPOINTS[endpoint]

            q_prompt = payload["prompt"]

            add_vision = endpoint == "infer_mc"
            prompt = self.processor.apply_chat_template(
                q_prompt,
                add_generation_prompt=True,
                tokenize=False,
                add_vision_id=add_vision,
            )

            image_inputs, video_inputs = process_vision_info(q_prompt)
            inputs = self.processor(
                text=[prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            if endpoint == "infer":
                outputs = self.model.generate(
                    **inputs, max_new_tokens=MAX_TOKENS, do_sample=False
                )

                trimmed = [
                    out[len(inp) :] for inp, out in zip(inputs.input_ids, outputs)
                ]

                text = self.processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
                return {"text": text}

            elif endpoint == "infer_mc":
                labels = (
                    "A",
                    "B",
                    "C",
                    "D",
                    "E",
                    "F",
                    "G",
                    "H",
                    "I",
                    "J",
                    "K",
                    "L",
                    "M",
                    "N",
                    "O",
                    "P",
                    "Q",
                    "R",
                    "S",
                    "T",
                    "U",
                    "V",
                    "W",
                    "X",
                    "Y",
                    "Z",
                )
                calibration_prompt = payload.get("calibration_prompt", None)
                with torch.no_grad():
                    out = self.model(**inputs)
                    next_logits = out.logits[:, -1, :].float()

                tok = (
                    self.processor.tokenizer
                    if hasattr(self.processor, "tokenizer")
                    else self.processor
                )
                label_ids = [self._single_token_id(tok, s) for s in labels]
                label_ids_t = torch.tensor(label_ids, device=next_logits.device)
                restricted = next_logits[:, label_ids_t]
                if calibration_prompt is not None:
                    null_text = self.processor.apply_chat_template(
                        calibration_prompt, tokenize=False, add_generation_prompt=True
                    )
                    null_inputs = self.processor(
                        text=[null_text], padding=True, return_tensors="pt"
                    ).to(self.device)
                    with torch.no_grad():
                        null_out = self.model(**null_inputs)
                        null_next_logits = null_out.logits[:, -1, :].float()

                    restricted = (
                        next_logits[:, label_ids_t] - null_next_logits[:, label_ids_t]
                    )

                probs = torch.softmax(restricted, dim=-1).squeeze(0).tolist()
                pred = labels[int(torch.tensor(probs).argmax().item())]

                return {"pred": pred, "probs": probs, "labels": list(labels)}

            else:
                return {"response": f"Endpoint: {endpoint}, not active"}


ENDPOINTS = {
    "infer": {
        "system_prompt": "",
    },
    "infer_mc": {
        "system_prompt": "",
    },
}


def parse_args():
    import socket
    import argparse
    from termcolor import colored
    import sys

    default_port = 12000
    default_host = socket.gethostname()
    default_model = "2.5_7"

    parser = argparse.ArgumentParser(
        description="Qwen VL Inference Server",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=default_port,
        help=(f"Host Port (default: {default_port})\n"),
    )

    parser.add_argument(
        "--host",
        type=str,
        default=default_host,
        choices=["localhost", default_host],
        help=(
            "Host binding for the server:\n"
            "\tlocalhost: Run only on this machine (not accessible externally)\n"
            f"\t{default_host}: Bind to your machine's hostname\n"
            f"(default: {default_host})"
        ),
    )

    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=default_model,
        choices=["2.5_7", "2.5_32", "3_30"],
        help=(
            "Which Qwen VL model to load:\n"
            "\t2.5_7: Qwen2.5-VL-7B-Instruct model\n"
            "\t2.5_32: Qwen2.5-VL-32B-Instruct model\n"
            "\t3_30: Qwen3-VL-30B-A3B-Instruct model\n"
            f"(default: {default_model})"
        ),
    )

    parser.add_argument(
        "-y",
        action="store_true",
        help="Confirm running with defaults if no overrides are provided.",
    )

    args = parser.parse_args()

    using_defaults = (
        args.port == default_port
        and args.host == default_host
        and args.model == default_model
    )

    if using_defaults and not args.y:
        print(colored("No overrides provided.", "yellow"))
        print(colored("Default configuration:", "cyan"))
        print(colored(f"  Port : {default_port}", "green"))
        print(colored(f"  Host : {default_host}", "green"))
        print(colored(f"  Model: {default_model}", "green"))
        print(colored("Use -y to confirm running with defaults.", "red"))
        sys.exit(0)

    print(colored("Configuration:", "cyan"))
    print(colored(f"  Port : {args.port}", "green"))
    print(colored(f"  Host : {args.host}", "green"))
    print(colored(f"  Model: {args.model}", "green"))

    return args


if __name__ == "__main__":
    args = parse_args()

    model_map = {
        "2.5_7": "Qwen/Qwen2.5-VL-7B-Instruct",
        "2.5_32": "Qwen/Qwen2.5-VL-32B-Instruct",
        "3_30": "Qwen/Qwen3-VL-30B-A3B-Instruct",
    }

    print("Loading model...")

    model = model_map.get(args.model)

    cfg = AutoConfig.from_pretrained(model)
    num_gpus = torch.cuda.device_count()
    while True:
        if cfg.text_config.num_attention_heads % num_gpus == 0:
            shards = num_gpus
            break
        num_gpus -= 1

    qwen = Qwen_VL_Server(name=model)

    print("Model loaded!")
    print(f"Hosting {model} on port {args.port}...")
    host_model(
        qwen, name="Qwen_VL", endpoints=ENDPOINTS, port=args.port, host=args.host
    )
