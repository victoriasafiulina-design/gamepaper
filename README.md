
# Сердце как метаболическая экосистема / The Heart as a Metabolic Ecosystem

Код и данные к статье: М. А. Гонотков, В. Ф. Сафиулина. Сердце как метаболическая экосистема: новая концепция клеточной конкуренции и кооперации (ИФ ФИЦ Коми НЦ УрО РАН, Сыктывкар).

Двумерная реакционно-диффузионная модель метаболического гомеостаза миокарда (решётка 64x64, анизотропия 2:1, 4 типа клеток). Скрипт выполняет ансамблевое моделирование (N = 20) для нормы и пяти патологий, анализ чувствительности, абляционный тест и статистическую обработку.

Файлы:
- скрипт модели (.py) — расчёты, статистика и генерация графиков
- fig3_histology_revised.png — пространственные карты сценариев (Рис. 3)
- протокол расчётов (.txt) — вывод ансамблевых метрик и p-значений

При запуске дополнительно создаются supp_fig_S2_gbase_revised.png, results_revised_ensemble.json и ensemble_raw.npz.

Запуск (Python 3.11+):
```bash
pip install numpy scipy matplotlib
python <script_name>.py
```

Контакты: victoria.safiulina@gmail.com, mikhail.gonotkov@list.ru
Госзадание FUUU-2022-0068 (№ 122040100036-3).

---

Code and data for the paper: M. A. Gonotkov, V. F. Safiulina. The Heart as a Metabolic Ecosystem: A New Concept of Cellular Competition and Cooperation (IPhys FRC Komi SC UB RAS, Syktyvkar, Russia).

A 2D reaction-diffusion model of myocardial metabolic homeostasis (64x64 lattice, 2:1 anisotropy, 4 cell populations). The script runs ensemble simulations (N = 20) for control and five pathologies, sensitivity analysis, an ablation test, and statistical analysis.

Files:
- simulation script (.py) — simulations, statistics, and plotting
- fig3_histology_revised.png — spatial maps of scenarios (Fig. 3)
- simulation log (.txt) — console output of metrics and p-values

Running the script also generates supp_fig_S2_gbase_revised.png, results_revised_ensemble.json, and ensemble_raw.npz.

Usage (Python 3.11+):
```bash
pip install numpy scipy matplotlib
python <script_name>.py
```

Contacts: victoria.safiulina@gmail.com, mikhail.gonotkov@list.ru
State assignment FUUU-2022-0068 (No. 122040100036-3).

Funding & Contact

• Funding: State Assignment No. FUUU-2022-0068 (Reg. No. 122040100036-3).
• Correspondence: Victoria F. Safiulina (victoria.safiulina@gmail.com, ORCID: 0009-0004-0994-4494), Mikhail A. Gonotkov (mikhail.gonotkov@list.ru).
