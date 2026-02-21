
read_data1=[]
read_data2=[]
with open("D:\Project\FL_learning\Federated-Learning-PyTorch-master\data_test_acc.txt", "r") as file:
    lines = file.readlines()
    for line in lines:
        d1, d2 = map(float, line.strip().split("\t"))
        read_data1.append(d1)
        read_data2.append(d2)
acc,rounds=[],[]
a=0.4
for i in range(116):
    for d1, d2 in zip(read_data1, read_data2):
        if d2>a:
            rounds.append(d1)
            acc.append(a)
            a=a+0.005
            break

with open("txt/acc_rounds_avg.txt", "w") as file:
    for d1, d2 in zip(acc, rounds):
        file.write(f"{d1:.3f}\t{int(d2)}\n")

