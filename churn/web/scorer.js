// Browser version of churn/scorer.py. tests/test_scorer_js.py checks they agree.
function makeScorer(model) {
  const fieldOf = model.features.map((name) => name.split("=")[0]);

  const toRow = (customer) =>
    model.features.map((name) => {
      const [field, choice] = name.split("=");
      return choice ? Number(customer[field] === choice) : Math.fround(customer[field]);
    });

  // Value of a tree. Splits on fields not in `known` are averaged over.
  function treeValue(tree, row, known, node = 0) {
    const feature = tree.feature[node];
    if (feature < 0) return tree.value[node];
    const left = tree.left[node];
    const right = tree.right[node];
    if (!known || known.includes(fieldOf[feature])) {
      return treeValue(tree, row, known, row[feature] <= tree.threshold[node] ? left : right);
    }
    const a = tree.cover[left];
    const b = tree.cover[right];
    return (a * treeValue(tree, row, known, left) + b * treeValue(tree, row, known, right)) / (a + b);
  }

  function probability(customer) {
    const row = toRow(customer);
    const logOdds = model.trees.reduce((sum, tree) => sum + treeValue(tree, row), model.base);
    return 1 / (1 + Math.exp(-logOdds));
  }

  const factorial = (n) => (n < 2 ? 1 : n * factorial(n - 1));

  // Shapley value of each field, in log-odds.
  function contributions(customer) {
    const row = toRow(customer);
    const totals = Object.fromEntries(Object.keys(model.fields).map((f) => [f, 0]));
    for (const tree of model.trees) {
      const used = [...new Set(tree.feature.filter((f) => f >= 0).map((f) => fieldOf[f]))];
      const n = used.length;
      const values = Array.from({ length: 2 ** n }, (_, mask) =>
        treeValue(tree, row, used.filter((_, i) => mask & (1 << i))));
      used.forEach((field, i) => {
        values.forEach((value, mask) => {
          if (mask & (1 << i)) return;
          const k = used.filter((_, j) => mask & (1 << j)).length;
          const weight = (factorial(k) * factorial(n - k - 1)) / factorial(n);
          totals[field] += weight * (values[mask | (1 << i)] - value);
        });
      });
    }
    return totals;
  }

  return { probability, contributions };
}
