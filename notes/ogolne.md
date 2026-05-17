# Ważne!

Wszystkie wizualizacje per net mają problem - liczą to samo za każdym razem.
Każda taka klasa wizualizacyjna per net spłaszcza macierze wag do 1 wielkiego wektora.
Trzeba zrobić jakąś klasę np. Monitor, która daje do wyboru jakie wizualizacje
mają być przeprowadzone i to właśnie ona spłaszcza te macierze i potem
przekazuje do wybranych wizualizacji per net. Takie centrum + dystrybutor wag.

Ogólnie to każda wizualizacja przyjmuje mlp.weights, niezależnie czy per net
czy per layer.

Można pod to podpiąć też Analyzer.

Taki Monitor może przyjmować liste klas odnoszącą sie wykresów

```python
monitor = Monitor([PerLayerMetricsChart(), PerNetTrajectoryChart()],
                  PerLayerAnalyzer()) 
```

i potem coś w stylu

```python
monitor.add_weights(mlp.weights)
```

i potem do każdego PerNet daje spłaszczone wagi, a do PerLayer oryginalne wagi
(zachowane w formie listy z np.array() wag).