# Generation and verification of genuine multipartite entanglement

How much does a readout error change the entanglement witness of a one-dimensional cluster state? This project simulates a superconducting-qubit circuit with noisy gates and readout. For the archived four-qubit example, readout errors shift the witness from $-0.4742$ to $-0.2532$. Inverting the readout model gives $-0.4670$.

读出误差会让一维 cluster state 的纠缠见证值偏多少？这个项目用稳定子线路模拟超导量子比特，分别处理门噪声和读出噪声。在仓库保存的四比特算例中，读出噪声把见证值从 $-0.4742$ 推到 $-0.2532$，用读出模型的逆矩阵校正后得到 $-0.4670$。

![Four-site X and Z measurement settings and the corresponding simulated witness values / 四比特测量基及模拟得到的纠缠见证值](figures/four-qubit-witness.png)

## Reproduce the archived result · 复核已有结果

From the repository root, run the following command with Python 3. It reads the final snapshot from each of the two archived measurement settings and uses only the standard library. Add `--json` for machine-readable results.

在仓库根目录运行下面的命令即可复核结果，只需 Python 3 标准库。程序分别读取两种测量设置的最后一组累计平均值，再算出见证值。加上 `--json` 可以输出机器可读的结果。

```sh
python scripts/analyze_archive.py
```

| Four-qubit estimate · 四比特估计值 | $p_\mathrm{even}$ | $p_\mathrm{odd}$ | $F_\mathrm{lower}$ | $W$ |
| --- | ---: | ---: | ---: | ---: |
| Before readout noise · 加读出噪声前 | 0.986417 | 0.987750 | 0.974167 | −0.474167 |
| After readout noise · 加读出噪声后 | 0.876917 | 0.876250 | 0.753167 | −0.253167 |
| Exact readout correction · 精确读出校正 | 0.983791 | 0.983165 | 0.966956 | −0.466956 |
| Factorized approximation · 因子化近似校正 | 0.984896 | 0.983314 | 0.968210 | −0.468210 |

The `Both` run used 12,000 simulated shots per setting. All four estimates share the same noisy gate trajectories within a setting. “Exact” refers to inverting the assumed independent readout channel. The sample averages still fluctuate. The factorized correction can introduce bias, so its $F_\mathrm{lower}$ is a diagnostic. The archive stores averages and supplies no statistical confidence interval.

`Both` 算例每种测量设置采样 12,000 次。同一设置下，表中四行用的是同一批带门噪声的轨迹。“精确校正”指对假定的独立读出噪声模型精确求逆，样本平均仍有统计涨落。因子化近似还可能引入偏差，因此最后一行的 $F_\mathrm{lower}$ 只适合比较校正效果。归档文件保存的是平均值，表中没有给出置信区间。

## Run a small simulation · 跑一个小算例

Use Python 3.12 or later for the pinned NumPy environment. The commands below use a fixed seed and 16 shots per setting to exercise the circuit, both correction methods and the analysis. Choose a fresh output directory for each run. Python 3.12 was used for verification.

模拟器和测试使用固定版本的 NumPy，需要 Python 3.12 或更新版本。下面固定随机种子，每种测量设置只采样 16 次，可以很快跑通线路、两种校正方法和结果分析。每次运行都使用新的输出目录。本仓库用 Python 3.12 验证了这些命令。

```sh
python -m pip install -r requirements.txt
python 1D_cluster_state_stabilizer.py 4 Both --shots 16 --seed 7 --output-dir runs/example
python scripts/analyze_archive.py --data-dir runs/example
python -m unittest discover -s tests
```

The two positional arguments select the chain length (even, 2–50) and correction mode (`None`, `Exact`, `Approx` or `Both`). The default count is $3000N$ shots per setting. Exact correction sums over $2^{N/2}$ accepted bit strings for each shot and becomes expensive on longer chains. Omitting `--output-dir` creates a unique folder under `runs/`. Its `run.json` records the seed, system size, shot count, correction mode and NumPy version.

两个位置参数分别是链长（2 到 50 之间的偶数）和读出校正方式（`None`、`Exact`、`Approx` 或 `Both`）。默认每种设置采样 $3000N$ 次。精确校正每次采样都要对 $2^{N/2}$ 个符合条件的比特串求和，长链的计算量会很大。省略 `--output-dir` 时，程序会在 `runs/` 下新建目录。目录内的 `run.json` 记录随机种子、链长、采样次数、校正方式和 NumPy 版本。

## What the witness measures · 见证值怎么算

A Hadamard gate on each site prepares the plus state. A controlled-Z on each nearest-neighbour bond then prepares the ideal open-chain cluster state. The simulator samples Pauli errors after the preparation and entangling layers, applies noise to the gates used for basis rotations, and finally flips measured bits using site- and outcome-dependent probabilities. The arrays at the top of the simulation driver specify the error rates.

先对每个比特做 Hadamard 门，再对每一对相邻比特做 controlled-Z 门，就得到开边界的一维 cluster state。模拟器在初态制备和纠缠门层后采样 Pauli 误差，也考虑测量前旋转基底时的门噪声。最后按各个比特的读出误差率翻转测量结果，读到 0 和 1 的错误概率可以不同。误差参数在模拟主程序开头。

The cluster stabilizers are $K_j=Z_{j-1}X_jZ_{j+1}$, omitting the missing neighbour at either end. Numbering sites from zero, one setting measures $X$ on even sites and $Z$ on odd sites. The second swaps $X$ and $Z$. A setting passes if every stabilizer centred on the selected sites has outcome $+1$. Let $p_\mathrm{even}$ and $p_\mathrm{odd}$ be those two pass probabilities. The cluster-state projector is the product of both setting projectors, which gives the fidelity bound and the witness below. A negative witness expectation certifies genuine multipartite entanglement.

稳定子为 $K_j=Z_{j-1}X_jZ_{j+1}$，在两端去掉链外的邻居。从第 0 个比特开始编号，第一种设置在偶数位测 $X$、奇数位测 $Z$，第二种对调。一次测量中，只要该组稳定子的结果全是 $+1$，就记为通过。两组的通过概率分别记作 $p_\mathrm{even}$ 和 $p_\mathrm{odd}$。两组投影算符相乘就是理想 cluster state 的投影算符，由此得到保真度下界和下面的纠缠见证。见证的期望值为负时，可以判定存在真正的多体纠缠。

$$
F\ \geq\ F_\mathrm{lower}=p_\mathrm{even}+p_\mathrm{odd}-1,
\qquad W=\frac{3}{2}-p_\mathrm{even}-p_\mathrm{odd}.
$$

## Code and data · 代码与数据

| File · 文件 | Role · 用途 |
| --- | --- |
| [1D_cluster_state_stabilizer.py](1D_cluster_state_stabilizer.py) | Circuit, calibrated model parameters and trajectory sampling · 构建线路、设置噪声参数并采样 |
| [Clifford_circuit_operations.py](Clifford_circuit_operations.py) | Binary tableau, Clifford gates and measurements · 用二进制 tableau 模拟 Clifford 门和测量 |
| [Readout_error_correction_functions.py](Readout_error_correction_functions.py) | Evaluate the projectors and correct readout · 计算通过概率并校正读出误差 |
| [data/](data/) | Eight original four-qubit CSV files, two per mode. The final block in each file contains the correctly normalized run average · 四比特算例的 8 个原始 CSV，每种模式两个文件，末尾一组数是归一化正确的最终平均值 |
| [scripts/analyze_archive.py](scripts/analyze_archive.py) | Read either the original CSVs or a fresh run · 从原始归档或新算例计算见证值 |
| [figures/plot_witness.py](figures/plot_witness.py) | Regenerate the figure with Matplotlib and a Chinese font · 安装 Matplotlib 和中文字体后，可从 `Both` 归档数据重画上图 |

This repository contains Dong Yuan's simulation code and four-qubit Monte Carlo outputs. To cite the software, use the repository URL and the revision you ran. The following papers describe the witness, the tableau simulation and the readout correction.

仓库收录袁冬的模拟代码和四比特 Monte Carlo 结果。引用代码时请注明仓库链接和使用的 commit。下面三篇论文分别给出纠缠见证、tableau 模拟和读出校正的方法。

- Géza Tóth and Otfried Gühne, *Detecting Genuine Multipartite Entanglement with Two Local Measurements*, Phys. Rev. Lett. **94**, 060501 (2005). [DOI](https://doi.org/10.1103/PhysRevLett.94.060501)
- Scott Aaronson and Daniel Gottesman, *Improved simulation of stabilizer circuits*, Phys. Rev. A **70**, 052328 (2004). [DOI](https://doi.org/10.1103/PhysRevA.70.052328)
- Chao Shen and Lu-Ming Duan, *Correcting detection errors in quantum state engineering through data processing*, New J. Phys. **14**, 053053 (2012). [DOI](https://doi.org/10.1088/1367-2630/14/5/053053)
