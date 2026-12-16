from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


cfg = importlib.import_module("00_frkg_config")
core = importlib.import_module("06_frkg_reasoning_core")
source_train = importlib.import_module("07_train_frkg_reasoning_dg")
masked_train = importlib.import_module("76_train_masked_target_mixstyle")
robust = importlib.import_module("79_masked_target_robust_prototype")


class PseudoTargetData(Dataset):
    def __init__(self, x, pseudo, mean, std):
        self.x = x
        self.pseudo = pseudo
        self.mean = np.asarray(mean, np.float32)[:, None]
        self.std = np.asarray(std, np.float32)[:, None]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        x = (self.x[index] - self.mean) / self.std
        x = np.roll(x, np.random.randint(-48, 49), axis=1)
        x = x * np.random.uniform(0.85, 1.15)
        x = x * np.random.uniform(0.92, 1.08, size=(cfg.INPUT_CHANNELS, 1)).astype(
            np.float32
        )
        if np.random.rand() < 0.5:
            x = x + np.random.normal(0, 0.01, size=x.shape).astype(np.float32)
        return torch.from_numpy(np.asarray(x, np.float32)), int(self.pseudo[index])


def select_balanced_pseudo(features, centers, keep_fraction):
    cost = robust.distances(features, centers, "cosine")
    order = cost.argsort(1)
    assignment = order[:, 0]
    margin = cost.gather(1, order[:, 1:2]).squeeze(1) - cost.gather(
        1, order[:, :1]
    ).squeeze(1)
    selected = []
    counts = []
    for index in range(len(cfg.FAULTS)):
        member = torch.where(assignment == index)[0]
        keep = max(1, math.ceil(len(member) * keep_fraction))
        chosen = member[margin[member].argsort(descending=True)[:keep]]
        selected.append(chosen)
        counts.append(len(chosen))
    selected = torch.cat(selected)
    return selected, assignment[selected], margin[selected], counts


def main():
    parser = argparse.ArgumentParser(
        description="Balanced high-confidence prototype self-training without Target labels"
    )
    parser.add_argument("--init-run", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--target-condition", required=True, choices=cfg.CONDITIONS)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--keep-fraction", type=float, default=0.5)
    parser.add_argument("--lambda-pseudo", type=float, default=0.1)
    parser.add_argument("--lambda-coral", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.keep_fraction <= 1:
        raise ValueError("keep-fraction must be in (0, 1]")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    state = torch.load(
        cfg.RUN_ROOT / args.init_run / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    conf = state["config"]
    sources = conf["source_conditions"]
    if args.target_condition != conf["target_condition"]:
        raise RuntimeError("Target condition does not match initialization")
    model = core.HierarchicalFRKGModel(
        state["graph"], conf["model_variant"], **conf.get("model_kwargs", {})
    ).to(device)
    model.load_state_dict(state["model"])
    model.set_retrieval_progress(1.0)
    mean, std = state["mean"], state["std"]

    source_x, source_y, source_meta = source_train.load_arrays(
        "train", sources, ["R01"]
    )
    source_val_x, source_val_y, source_val_meta = source_train.load_arrays(
        "test", sources, ["R01"]
    )
    source_dataset = source_train.Data(
        source_x,
        source_y,
        source_meta,
        mean,
        std,
        augment=True,
        normalization="source_zscore",
        amplitude_scale_min=0.5,
        amplitude_scale_max=1.25,
    )
    source_loader = DataLoader(
        source_dataset,
        batch_sampler=source_train.DomainClassBalancedSampler(
            source_meta, args.batch_size, args.seed
        ),
    )
    source_val_loader = DataLoader(
        source_train.Data(
            source_val_x,
            source_val_y,
            source_val_meta,
            mean,
            std,
            normalization="source_zscore",
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )

    with torch.no_grad():
        source_parts = robust.extract(
            model, source_x, mean, std, args.batch_size, device
        )
        source_features = robust.select_feature(source_parts, "z_signal", "cosine")
        initial = robust.prototypes(source_features, source_y)
        target_x = masked_train.load_unlabeled_target(
            args.target_condition, "train", "R01"
        )
        target_parts = robust.extract(
            model, target_x, mean, std, args.batch_size, device
        )
        target_features = robust.select_feature(target_parts, "z_signal", "cosine")
        centers = robust.robust_adapt(
            initial,
            target_features,
            "cosine",
            iterations=1,
            anchor=0.0,
            keep_fraction=1.0,
        )
        selected, pseudo, margins, selected_counts = select_balanced_pseudo(
            target_features, centers, args.keep_fraction
        )

    target_dataset = PseudoTargetData(
        target_x[selected.detach().cpu().numpy()],
        pseudo.detach().cpu().numpy(),
        mean,
        std,
    )
    target_loader = DataLoader(
        target_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    domain_id = {condition: index for index, condition in enumerate(sources)}
    output = cfg.RUN_ROOT / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    output_conf = {
        **conf,
        "version": "FRKG_V2_MASKED_TARGET_BALANCED_PROTOTYPE_SELFTRAIN",
        "init_run": args.init_run,
        "target_unlabeled_train_signals_used": True,
        "target_training_labels_loaded": False,
        "target_labels_used_for_training": False,
        "target_pseudo_labels_used_for_training": True,
        "target_labels_used_for_model_selection": False,
        "target_reasoning_masked": True,
        "target_reasoning_loaded": False,
        "target_normalization_statistics_recomputed": False,
        "batchnorm_running_statistics_frozen": True,
        "normalization": "source_zscore",
        "pseudo_source": "source-anchored unlabeled Target z_signal prototype clustering",
        "pseudo_keep_fraction": args.keep_fraction,
        "pseudo_selected_counts": selected_counts,
        "pseudo_selected_samples": len(selected),
        "pseudo_margin_mean": float(margins.mean()),
        "lambda_pseudo": args.lambda_pseudo,
        "lambda_coral": args.lambda_coral,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    (output / "training_config.json").write_text(
        json.dumps(output_conf, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    logs = []
    start = time.perf_counter()
    best = (-1.0, -1.0)
    target_iterator = iter(target_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        masked_train.freeze_batchnorm_statistics(model)
        totals = np.zeros(4, np.float64)
        for batch in source_loader:
            try:
                target_signal, target_pseudo = next(target_iterator)
            except StopIteration:
                target_iterator = iter(target_loader)
                target_signal, target_pseudo = next(target_iterator)
            source_signal = batch["signal"].to(device)
            source_labels = batch["label"].to(device)
            source_domains = torch.tensor(
                [domain_id[value] for value in batch["condition"]], device=device
            )
            target_signal = target_signal.to(device)
            target_pseudo = target_pseudo.to(device)
            count = len(source_signal)
            signal = torch.cat([source_signal, target_signal])
            domains = torch.cat(
                [
                    source_domains,
                    torch.full(
                        (len(target_signal),),
                        len(sources),
                        device=device,
                        dtype=torch.long,
                    ),
                ]
            )
            masked_labels = torch.cat([source_labels, -target_pseudo - 1])
            result = model(signal, domains, masked_labels)
            source_loss = nn.functional.cross_entropy(
                result["logits"][:count], source_labels, label_smoothing=0.05
            )
            pseudo_loss = nn.functional.cross_entropy(
                result["logits"][count:], target_pseudo, label_smoothing=0.05
            )
            coral = masked_train.coral_loss(
                result["z_signal"][:count], result["z_signal"][count:]
            ) + masked_train.coral_loss(
                result["z_reason"][:count], result["z_reason"][count:]
            )
            loss = (
                source_loss
                + args.lambda_pseudo * pseudo_loss
                + args.lambda_coral * coral
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            totals += [float(loss), float(source_loss), float(pseudo_loss), float(coral)]
        scheduler.step()
        validation = source_train.evaluate(model, source_val_loader, device)
        row = {
            "epoch": epoch,
            "loss": totals[0] / len(source_loader),
            "source_loss": totals[1] / len(source_loader),
            "pseudo_loss": totals[2] / len(source_loader),
            "coral_loss": totals[3] / len(source_loader),
            "source_val_accuracy": validation["accuracy"],
            "source_val_macro_f1": validation["macro_f1"],
            "elapsed_sec": time.perf_counter() - start,
        }
        logs.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        score = (validation["macro_f1"], validation["accuracy"])
        if score > best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": output_conf,
                    "mean": mean,
                    "std": std,
                    "graph": state["graph"],
                    "source_validation": validation,
                },
                output / "best_model.pt",
            )
    torch.save(
        {
            "model": model.state_dict(),
            "config": output_conf,
            "mean": mean,
            "std": std,
            "graph": state["graph"],
            "source_validation": source_train.evaluate(model, source_val_loader, device),
        },
        output / "final_model.pt",
    )
    with (output / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=logs[0].keys())
        writer.writeheader()
        writer.writerows(logs)


if __name__ == "__main__":
    main()
