# Ważne!

Wszystkie wizualizacje per net mają problem - liczą to samo za każdym razem.
Każda taka klasa wizualizacyjna per net spłaszcza macierze wag do 1 wielkiego wektora.
Trzeba zrobić jakąś klasę np. Monitor, która daje do wyboru jakie wizualizacje
mają być przeprowadzone i to właśnie ona spłaszcza te macierze i potem
przekazuje do wybranych wizualizacji per net.

Ogólnie to każda wizualizacja przyjmuje mlp.weights, niezależnie czy per net
czy per layer.