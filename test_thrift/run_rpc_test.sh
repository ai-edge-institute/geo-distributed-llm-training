thrift -r --gen py tutorial.thrift
python worker0.py
python worker1.py --master_addr localhost --username <your username> --password <your password>
