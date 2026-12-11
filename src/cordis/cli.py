"""Punto de entrada único. Cada comando corresponde a una parte del proyecto."""
import argparse

from .common import config, seed_everything


def main(argv=None):
    parser = argparse.ArgumentParser(description="Proyecto CORDIS en cuatro partes")
    parser.add_argument("--config", default=None, help="Configuración JSON (rutas relativas al proyecto)")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ["prepare", "explore", "download-model", "contextual", "evaluate", "report", "all"]:
        sub.add_parser(command)
    lexical = sub.add_parser("features")
    lexical.add_argument("--representations", nargs="+", choices=["tfidf", "word2vec"], default=["tfidf", "word2vec"])
    for command in ["classical", "neural", "finetune", "extension"]:
        p = sub.add_parser(command)
        p.add_argument("--levels", nargs="+", type=int, choices=[1, 2], default=[2, 1])
        if command in ["classical", "neural"]:
            p.add_argument("--representations", nargs="+", choices=["tfidf", "word2vec", "contextual"],
                           default=["tfidf", "word2vec", "contextual"])
    args = parser.parse_args(argv)
    cfg = config(args.config)
    seed_everything(cfg["seed"], cfg["torch_threads"])
    if args.command == "prepare":
        from .part1_data import prepare
        prepare(cfg)
    elif args.command == "explore":
        from .exploration import explore
        explore(cfg)
    elif args.command == "features":
        from .representations import build_lexical
        build_lexical(cfg, args.representations)
    elif args.command == "download-model":
        from .representations import download_model
        download_model(cfg)
    elif args.command == "contextual":
        from .representations import build_contextual
        build_contextual(cfg)
    elif args.command == "classical":
        from .part2_classical import train_baseline, train_classical
        for level in args.levels:
            train_baseline(cfg, level)
            for representation in args.representations:
                train_classical(cfg, representation, level)
    elif args.command == "neural":
        from .part3_neural import train_neural
        for level in args.levels:
            for representation in args.representations:
                train_neural(cfg, representation, level)
    elif args.command == "finetune":
        from .part4_finetune import train_finetune
        for level in args.levels:
            train_finetune(cfg, level)
    elif args.command == "extension":
        from .extension import train_extension
        for level in args.levels:
            train_extension(cfg, level)
    elif args.command == "evaluate":
        from .reporting import evaluate
        evaluate(cfg)
    elif args.command == "report":
        from .reporting import render_report
        render_report(cfg)
    elif args.command == "all":
        # El orden fija todos los candidatos ANTES de abrir test.
        commands = ["prepare", "explore", "features", "download-model", "contextual",
                    "classical", "neural", "finetune", "extension", "evaluate", "report"]
        for command in commands:
            child = (["--config", args.config] if args.config else []) + [command]
            main(child)


if __name__ == "__main__":
    main()
