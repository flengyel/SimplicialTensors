# Reproducing the unstable Adams comparisons

[Five unstable sphere groups at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. The script checks their finite chart inputs. It runs under Python 3.10 or later with the standard library.

Retrieve `E2_76.csv` through `E8_76.csv` from the [pinned Adams-EHP chart directory](https://github.com/jfbaer/adams-ehp/tree/765bf2f13b8022a7e3c016ba419d778b9a8901df/charts/data). One way to do this from the repository root is

```sh
charts=$(mktemp -d)
revision=765bf2f13b8022a7e3c016ba419d778b9a8901df
for page in 2 3 4 5 6 7 8
do
    file="E${page}_76.csv"
    curl -fsSL "https://raw.githubusercontent.com/jfbaer/adams-ehp/${revision}/charts/data/${file}" -o "${charts}/${file}" || exit
done
python3 experiments/sphere_adams_comparison.py "$charts"
```

The program compares each full file with its Git blob hash. It checks the high-filtration cutoff, lists the possible differential targets, and checks the suspension, doubling, and EHP comparisons at the relevant bidegrees. In the reference data an `E` entry with multiple target names denotes their mod-two sum. The `nulldif` column can retain possible differentials from earlier pages and their page numbers are determined by the difference in filtration. [CSV format in the chart exporter](https://github.com/jfbaer/adams-ehp/blob/765bf2f13b8022a7e3c016ba419d778b9a8901df/python/ehp_adams.py#L1363-L1374)

The script reports five cyclic decompositions. For $\pi_{49}(S^{16})_{(2)}$ it checks the suspension on all nine classes from the 15-sphere, the two Hopf images, the stabilizations used in the proof, and the cancellation in filtration six. That cancellation places the eightfold multiple in filtration at least seven. The [extension proof](../research/unstable_sphere_groups_at_two.md#splitting-the-extension-on-the-16-sphere) uses EHP and a desuspension argument to show that the multiple vanishes. The script takes the homotopy-group values and the topological argument as mathematical inputs.
