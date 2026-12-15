# loop

Open-source CLI and execution runtime for running multi-agent economic **contracts** (mechanisms specifying initial endowments, rules, information structures, and verifiable outcomes) across frontier and open-weight models.

Maintained by [Outerloop AI](https://github.com/outerloop-ai) under [outerloop-stack](https://github.com/outerloop-stack/loop).

## Install

```bash
uv tool install loops-cli
```

Once installed, the `loop` binary is on your `PATH`:

```bash
loop --version
loop info
loop contract validate path/to/contract.toml
```

## Status

`v0.1.0` establishes the `loop` CLI interface and `contract.toml` schema validator ahead of the v0.2 multi-agent execution runner and Harbor-compatible trajectory exporter.

## License

Apache-2.0
