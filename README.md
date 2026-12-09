# UPC 硬件仿真发布包

在 Linux x86-64 上使用 `/usr/bin/python3` 运行，已验证 Python 3.12。仿真器依赖 glibc 和 libstdc++，部分 checker 使用 GCC 编译包内的 C 参考模型。

```sh
/usr/bin/python3 -B run_all.py -case cw12_Stencil
/usr/bin/python3 -B run_all.py -regression
```

`app/<case>/` 保存冻结镜像、参考数据和逐例 checker：固定参考用例统一通过 `run/scripts/release_bitmatch.py` 执行严格比对；多帧、地址配对或浮点 `cmodel` 高性能用例使用各自专用 checker（依赖的 `app/c_model/` 与 `uasm_ref/` 均随包内置）。`hw/upc_rls_nw.vrl` 是默认仿真器。`run/scripts/` 提供公共比对、镜像解析和汇总功能。

单例日志写入 `run/log/single/<case>/<运行编号>/`。全量回归按时间戳写入 `run/log/<批次>/`，不覆盖历史批次；每例保留 checker 日志和端口快照，仓库随版留存最新一次全量回归的纯文本汇总与逐例日志。`summary.log` 每例一行，`bitmatch` 显示状态及可核实的匹配字数/期望字数。多组数值按 checker 的性能段顺序排列，单位见该例日志。`alu_II` 等于净周期数乘参与的等效 ALU 数，1 个 Heavy 计 1，1 个 Medm 计 2。`-` 表示该项没有可用测量。出现 `FAIL` 或 `BLOCKED` 时回归返回非零退出码。

[本次 95 例回归汇总](doc/regression_summary.txt)
