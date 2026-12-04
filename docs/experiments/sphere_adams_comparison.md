# Reproducing the unstable Adams comparisons

[Four unstable sphere groups and one order at the prime two](../research/unstable_sphere_groups_at_two.md) gives the order and extension arguments. The script checks their finite chart inputs. It runs under Python 3.10 or later with the standard library.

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

The script reports four cyclic decompositions and the order $2^{13}$ of the 2-primary part of $\pi_{49}(S^{16})$. The argument uses the published chart calculations and prior homotopy-group values as inputs.
