from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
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


class TargetTwoView(Dataset):
    def __init__(self, x, mean, std):
        self.x = x
        self.mean = np.asarray(mean, np.float32)[:, None]
        self.std = np.asarray(std, np.float32)[:, None]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        base = np.asarray((self.x[index] - self.mean) / self.std, np.float32)
        weak = np.roll(base, np.random.randint(-24, 25), axis=1)
        if np.random.rand() < 0.3:
            weak = weak + np.random.normal(0, 0.005, size=weak.shape).astype(np.float32)
        strong = np.roll(base, np.random.randint(-96, 97), axis=1)
        strong = strong * np.random.uniform(0.7, 1.3)
        strong = strong * np.random.uniform(0.85, 1.15, size=(cfg.INPUT_CHANNELS, 1)).astype(np.float32)
        if np.random.rand() < 0.7:
            strong = strong + np.random.normal(0, 0.015, size=strong.shape).astype(np.float32)
        return torch.from_numpy(np.asarray(weak, np.float32)), torch.from_numpy(
            np.asarray(strong, np.float32)
        )


def balanced_confidence_mask(probability, keep_fraction, minimum_confidence):
    confidence, pseudo = probability.max(1)
    selected = torch.zeros(len(probability), dtype=torch.bool, device=probability.device)
    counts = []
    for label in range(len(cfg.FAULTS)):
        member = torch.where(pseudo == label)[0]
        if not len(member):
            counts.append(0)
            continue
        keep = max(1, int(np.ceil(len(member) * keep_fraction)))
        chosen = member[confidence[member].argsort(descending=True)[:keep]]
        chosen = chosen[confidence[chosen] >= minimum_confidence]
        selected[chosen] = True
        counts.append(int(len(chosen)))
    return selected, pseudo, confidence, counts


def classwise_alignment(source, target, source_labels, target_labels, target_mask):
    losses = []
    for label in range(len(cfg.FAULTS)):
        source_mask = source_labels == label
        target_class = target_mask & (target_labels == label)
        if source_mask.sum() < 2 or target_class.sum() < 2:
            continue
        losses.append(masked_train.coral_loss(source[source_mask], target[target_class]))
    return torch.stack(losses).mean() if losses else source.new_zeros(())


def source_think_losses(output, batch, device):
    reason_mask = batch["reason_mask"].to(device).bool()
    zero = output["z_reason"].new_zeros(())
    if not reason_mask.any():
        return zero, zero
    mechanism = batch["targets"]["mechanism"].to(device)
    mechanism_weight = mechanism[reason_mask] / mechanism[reason_mask].sum(
        1, keepdim=True
    ).clamp_min(1)
    think_teacher = torch.nn.functional.normalize(
        mechanism_weight @ output["mechanism_nodes"].detach(), dim=1
    )
    reason_loss = (
        1
        - torch.nn.functional.cosine_similarity(
            output["z_reason"][: len(reason_mask)][reason_mask], think_teacher, dim=1
        )
    ).mean()
    path_losses = []
    for level in cfg.LEVELS:
        path_losses.append(
            torch.nn.functional.binary_cross_entropy_with_logits(
                output["path_logits"][level][: len(reason_mask)][reason_mask],
                batch["targets"][level].to(device)[reason_mask],
            )
        )
    return reason_loss, torch.stack(path_losses).mean()


@torch.no_grad()
def update_ema(teacher, student, decay):
    for teacher_parameter, student_parameter in zip(
        teacher.parameters(), student.parameters()
    ):
        teacher_parameter.mul_(decay).add_(student_parameter, alpha=1 - decay)


@torch.no_grad()
def target_audit(model, x, mean, std, batch_size, device):
    dataset = masked_train.UnlabeledTargetData(x, mean, std, False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probability = []
    model.eval()
    for signal in loader:
        probability.append(model(signal.to(device))["logits"].softmax(1).cpu())
    probability = torch.cat(probability).clamp_min(1e-8)
    conditional_entropy = float(
        (-(probability * probability.log()).sum(1)).mean()
    )
    marginal = probability.mean(0)
    marginal_entropy = float(-(marginal * marginal.log()).sum())
    return {
        "conditional_entropy": conditional_entropy,
        "marginal_entropy": marginal_entropy,
        "mutual_information": marginal_entropy - conditional_entropy,
        "mean_probability": marginal.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Masked-Target EMA teacher with Source Think supervision"
    )
    parser.add_argument("--init-run", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--target-condition", required=True, choices=cfg.CONDITIONS)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--keep-fraction", type=float, default=0.5)
    parser.add_argument("--minimum-confidence", type=float, default=0.55)
    parser.add_argument("--lambda-pseudo", type=float, default=0.15)
    parser.add_argument("--lambda-class-align", type=float, default=0.03)
    parser.add_argument("--lambda-balance", type=float, default=0.01)
    parser.add_argument("--lambda-reason", type=float, default=0.15)
    parser.add_argument("--lambda-path", type=float, default=0.10)
    parser.add_argument(
        "--disable-source-think",
        action="store_true",
        help=(
            "Do not load or optimize Source Think targets. This is required for the "
            "full no-Think ablation initialized from a no-Think Source checkpoint."
        ),
    )
    parser.add_argument("--disable-distribution-alignment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
    base_config = state["config"]
    sources = base_config["source_conditions"]
    if base_config["target_condition"] != args.target_condition:
        raise RuntimeError("Target condition does not match initialization")
    if (
        base_config.get("reasoning_supervision") != "structured"
        and not args.disable_source_think
    ):
        raise RuntimeError(
            "A non-structured Source checkpoint requires --disable-source-think"
        )

    model = core.HierarchicalFRKGModel(
        state["graph"], base_config["model_variant"], **base_config.get("model_kwargs", {})
    ).to(device)
    model.load_state_dict(state["model"])
    model.set_retrieval_progress(1.0)
    teacher = copy.deepcopy(model).to(device).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    mean, std = state["mean"], state["std"]

    source_x, source_y, source_meta = source_train.load_arrays(
        "train", sources, ["R01"]
    )
    source_val_x, source_val_y, source_val_meta = source_train.load_arrays(
        "test", sources, ["R01"]
    )
    if args.disable_source_think:
        think_targets = {}
        sizes = {
            level: len(state["graph"]["names_by_level"][level])
            for level in cfg.LEVELS
        }
    else:
        think_targets, sizes = source_train.structured_targets(
            sources,
            base_config.get("reason_repeat", "R01"),
            state["graph"],
            base_config.get("structured_variant", ""),
        )
    source_dataset = source_train.Data(
        source_x,
        source_y,
        source_meta,
        mean,
        std,
        think_targets,
        sizes,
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
            sizes=sizes,
            normalization="source_zscore",
        ),
        batch_size=args.batch_size,
        shuffle=False,
    )
    target_x = masked_train.load_unlabeled_target(
        args.target_condition, "train", "R01"
    )
    target_loader = DataLoader(
        TargetTwoView(target_x, mean, std),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    domain_id = {condition: index for index, condition in enumerate(sources)}
    target_probability_ema = torch.full(
        (len(cfg.FAULTS),), 1 / len(cfg.FAULTS), device=device
    )
    source_prior = target_probability_ema.clone()

    output = cfg.RUN_ROOT / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    config = {
        **base_config,
        "version": (
            "FRKG_V2_MASKED_TARGET_NO_THINK_EMA"
            if args.disable_source_think
            else "FRKG_V2_MASKED_TARGET_THINK_EMA"
        ),
        "init_run": args.init_run,
        "target_unlabeled_train_signals_used": True,
        "target_training_labels_loaded": False,
        "target_labels_used_for_training": False,
        "target_labels_used_for_model_selection": False,
        "target_reasoning_masked": True,
        "target_reasoning_loaded": False,
        "source_reasoning_loaded": not args.disable_source_think,
        "source_structured_think_supervision": not args.disable_source_think,
        "source_think_conditions": sources if not args.disable_source_think else [],
        "all_think_disabled": args.disable_source_think,
        "target_normalization_statistics_recomputed": False,
        "batchnorm_running_statistics_frozen": True,
        "normalization": "source_zscore",
        "window_channel_zscore_used": False,
        "ema_decay": args.ema_decay,
        "ema_enabled": args.ema_decay > 0.0,
        "pseudo_keep_fraction": args.keep_fraction,
        "minimum_confidence": args.minimum_confidence,
        "lambda_pseudo": args.lambda_pseudo,
        "lambda_class_align": args.lambda_class_align,
        "lambda_balance": args.lambda_balance,
        "lambda_reason": 0.0 if args.disable_source_think else args.lambda_reason,
        "lambda_path": 0.0 if args.disable_source_think else args.lambda_path,
        "distribution_alignment_enabled": not args.disable_distribution_alignment,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    (output / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    best_score = -1e9
    logs = []
    start = time.perf_counter()
    target_iterator = iter(target_loader)
    for epoch in range(1, args.epochs + 1):
        model.train()
        masked_train.freeze_batchnorm_statistics(model)
        totals = np.zeros(8, np.float64)
        accepted_counts = np.zeros(len(cfg.FAULTS), np.int64)
        for batch in source_loader:
            try:
                target_weak, target_strong = next(target_iterator)
            except StopIteration:
                target_iterator = iter(target_loader)
                target_weak, target_strong = next(target_iterator)
            source_signal = batch["signal"].to(device)
            source_labels = batch["label"].to(device)
            source_domains = torch.tensor(
                [domain_id[value] for value in batch["condition"]], device=device
            )
            target_weak = target_weak.to(device)
            target_strong = target_strong.to(device)
            with torch.no_grad():
                teacher_probability = teacher(target_weak)["logits"].softmax(1)
                target_probability_ema.mul_(0.95).add_(
                    teacher_probability.mean(0), alpha=0.05
                )
                if args.disable_distribution_alignment:
                    adjusted = teacher_probability
                else:
                    adjusted = teacher_probability * (
                        source_prior / target_probability_ema.clamp_min(1e-4)
                    )
                    adjusted = adjusted / adjusted.sum(1, keepdim=True).clamp_min(1e-8)
                selected, pseudo, _, class_counts = balanced_confidence_mask(
                    adjusted, args.keep_fraction, args.minimum_confidence
                )
                accepted_counts += np.asarray(class_counts)

            count = len(source_signal)
            combined = torch.cat([source_signal, target_strong])
            domains = torch.cat(
                [
                    source_domains,
                    torch.full(
                        (len(target_strong),),
                        len(sources),
                        dtype=torch.long,
                        device=device,
                    ),
                ]
            )
            masked_labels = torch.cat([source_labels, -pseudo - 1])
            result = model(combined, domains, masked_labels)
            source_loss = nn.functional.cross_entropy(
                result["logits"][:count], source_labels, label_smoothing=0.05
            )
            pseudo_loss = (
                nn.functional.cross_entropy(
                    result["logits"][count:][selected], pseudo[selected], label_smoothing=0.05
                )
                if selected.any()
                else source_loss.new_zeros(())
            )
            signal_align = classwise_alignment(
                result["z_signal"][:count],
                result["z_signal"][count:],
                source_labels,
                pseudo,
                selected,
            )
            reason_align = classwise_alignment(
                result["z_reason"][:count],
                result["z_reason"][count:],
                source_labels,
                pseudo,
                selected,
            )
            if args.disable_source_think:
                think_reason = source_loss.new_zeros(())
                think_path = source_loss.new_zeros(())
            else:
                think_reason, think_path = source_think_losses(result, batch, device)
            target_mean = result["logits"][count:].softmax(1).mean(0).clamp_min(1e-8)
            balance = (target_mean * (target_mean.log() - source_prior.log())).sum()
            loss = (
                source_loss
                + args.lambda_pseudo * pseudo_loss
                + args.lambda_class_align * (signal_align + reason_align)
                + args.lambda_balance * balance
                + (0.0 if args.disable_source_think else args.lambda_reason)
                * think_reason
                + (0.0 if args.disable_source_think else args.lambda_path) * think_path
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(teacher, model, args.ema_decay)
            totals += [
                float(loss),
                float(source_loss),
                float(pseudo_loss),
                float(signal_align),
                float(reason_align),
                float(think_reason),
                float(think_path),
                float(balance),
            ]
        scheduler.step()
        validation = source_train.evaluate(teacher, source_val_loader, device)
        audit = target_audit(teacher, target_x, mean, std, args.batch_size, device)
        row = {
            "epoch": epoch,
            "loss": totals[0] / len(source_loader),
            "source_loss": totals[1] / len(source_loader),
            "pseudo_loss": totals[2] / len(source_loader),
            "signal_class_align": totals[3] / len(source_loader),
            "reason_class_align": totals[4] / len(source_loader),
            "source_think_reason": totals[5] / len(source_loader),
            "source_think_path": totals[6] / len(source_loader),
            "target_balance": totals[7] / len(source_loader),
            "accepted_per_class": accepted_counts.tolist(),
            "source_val_accuracy": validation["accuracy"],
            "source_val_macro_f1": validation["macro_f1"],
            **audit,
            "elapsed_sec": time.perf_counter() - start,
        }
        logs.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        score = validation["macro_f1"] + 0.01 * audit["mutual_information"]
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model": teacher.state_dict(),
                    "config": config,
                    "mean": mean,
                    "std": std,
                    "graph": state["graph"],
                    "source_validation": validation,
                    "target_unlabeled_audit": audit,
                },
                output / "best_model.pt",
            )
    torch.save(
        {
            "model": teacher.state_dict(),
            "config": config,
            "mean": mean,
            "std": std,
            "graph": state["graph"],
            "source_validation": source_train.evaluate(
                teacher, source_val_loader, device
            ),
            "target_unlabeled_audit": target_audit(
                teacher, target_x, mean, std, args.batch_size, device
            ),
        },
        output / "final_model.pt",
    )
    with (output / "training_log.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=logs[0].keys())
        writer.writeheader()
        writer.writerows(logs)


if __name__ == "__main__":
    main()
