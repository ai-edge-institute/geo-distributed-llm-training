import json
import parameters
import os

IS_ALLREDUCE = True


# PLACEMENT_FILE = "init_placement.json"
# PLACEMENT_FILE = "final_placement.json"
PLACEMENT_FILE = "our_products_placement.json"
PLACEMENT_FILE = "dgl_products_placement.json"

SERVER_IP = [
    "10.28.1.21",
    "10.28.1.22",
    "10.28.1.23",
    "10.28.1.25"
]

EPOCH = 5
BATCH_SIZE = 2000
TRAINING_NODE = 153431  # for reddit
# TRAINING_NODE = 196615 # for ogb-products

if __name__ == '__main__':
    para = parameters.Parameters()
    num_server = len(SERVER_IP)
    assert num_server == para.num_server
    num_sampler_per_worker = para.num_sampler_per_worker

    with open(PLACEMENT_FILE, "r") as f:
        placement = json.load(f)

    server_command = []
    server_worker_gpu_count = []
    for i in range(num_server):
        server_command.append({})
        server_command[i]['g'] = []
        server_command[i]['s'] = []
        server_command[i]['w'] = []
        server_command[i]['p'] = []

        server_worker_gpu_count.append(0)

    for component in placement.keys():
        if component[0] == "g":     # graph store server
            place_server = placement[component]
            command = "bash run_server.sh {} &".format(place_server)
            print(component + ": " + command)
            server_command[place_server]['g'].append(command)
        elif component[0] == "s":   # sampler
            place_server = placement[component]

            associate_worker = "w" + str(int(component[1:]) // num_sampler_per_worker)
            worker_placed_server = placement[associate_worker]
            worker_port = str(20000 + int(associate_worker[1:]))
            #print(component, associate_worker, worker_port)

            if worker_placed_server == place_server:
                worker_ip = "127.0.0.1"
            else:
                worker_ip = SERVER_IP[worker_placed_server]

            # bash run_sampler.sh 127.0.0.1 20000 > output/s0.txt &
            command = "bash run_sampler.sh {} {} &".format(worker_ip, worker_port)
            print(component + ": " + command)
            server_command[place_server]['s'].append(command)
        elif component[0] == "w":   # worker
            place_server = placement[component]

            if IS_ALLREDUCE:
                ps_ip = "no_ps"
            else:
                ps_ip = SERVER_IP[placement["p0"]]

            if IS_ALLREDUCE:
                master_ip = SERVER_IP[placement["w0"]]
                print("Master IP is {}.".format(master_ip))


            worker_port = str(20000 + int(component[1:]))
            worker_rank = int(component[1:]) + 1
            worker_gpu = server_worker_gpu_count[place_server]
            server_worker_gpu_count[place_server] += 1

            if IS_ALLREDUCE:
                command = "python train_worker.py --num_samplers {} --port {} \\\n\t\t" \
                          "--num_trainers {} --master_addr {} \\\n\t\t" \
                          "--steps_per_partition {} \\\n\t\t" \
                          "--rank {} --num_epochs {} --gpu_id {} &".format(num_sampler_per_worker, worker_port,
                                                                           para.num_worker, master_ip,
                                                                           TRAINING_NODE // BATCH_SIZE, worker_rank - 1,
                                                                           EPOCH, worker_gpu)
            else:
                command = "python train_worker.py --num_samplers {} --port {} \\\n\t\t" \
                          "--num_trainers {} --ps_addr {} \\\n\t\t" \
                          "--steps_per_partition {} \\\n\t\t" \
                          "--rank {} --num_epochs {} --gpu_id {} &".format(num_sampler_per_worker, worker_port,
                                                                         para.num_worker, ps_ip, TRAINING_NODE//BATCH_SIZE, worker_rank,
                                                                         EPOCH, worker_gpu)
            print(component + ":")
            print(command)
            server_command[place_server]['w'].append(command)
        elif component[0] == "p":   #ps
            if IS_ALLREDUCE:
                continue
            place_server = placement[component]

            ps_ip = SERVER_IP[place_server]

            # bash run_ps.sh 10.28.1.23 > output/p0.txt &
            command = "bash run_ps.sh {} {} {} &".format(para.num_worker, ps_ip, TRAINING_NODE//BATCH_SIZE)
            print(component + ": " + command)
            server_command[place_server]['p'].append(command)
        else:
            assert 1 == 0

    if not os.path.isdir('dgl_allreduce_script'):
        os.makedirs('dgl_allreduce_script')
        print("created folder : " + 'script')

    for server in range(num_server):
        print("write to {} script".format(server))
        script_wp = open('script/run_server_{}_worker_and_ps.sh'.format(server), 'w')
        script_sg = open('script/run_server_{}_graph_and_sampler.sh'.format(server), 'w')

        num_all_sampler = para.num_worker * para.num_sampler_per_worker + 1
        if IS_ALLREDUCE:
            num_all_sampler = para.num_worker * para.num_sampler_per_worker

        script_wp.write("# {}\n\n".format(SERVER_IP[server]))
        script_wp.write("export DGL_NUM_CLIENT={}\n\n".format(num_all_sampler))
        script_wp.write("rm -rf output\n")
        script_wp.write("mkdir output\n\n")

        script_sg.write("# {}\n\n".format(SERVER_IP[server]))
        script_sg.write("export DGL_NUM_CLIENT={}\n\n".format(num_all_sampler))
        script_sg.write("rm -rf *.dat\n\n")

        if len(server_command[server]['g']) > 0:
            script_sg.write("# graph store server\n")
            for command in server_command[server]['g']:
                script_sg.write(command + "\n")
            script_sg.write("\n")

        if len(server_command[server]['s']) > 0:
            script_sg.write("# sampler\n")
            for command in server_command[server]['s']:
                script_sg.write(command + "\n")
            script_sg.write("\n")

        if len(server_command[server]['w']) > 0:
            script_wp.write("# worker\n")
            for command in server_command[server]['w']:
                script_wp.write(command + "\n")
            script_wp.write("\n")

        if len(server_command[server]['p']) > 0:
            script_wp.write("# parameter server\n")
            for command in server_command[server]['p']:
                script_wp.write(command + "\n")
            script_wp.write("\n")

        script_wp.write("wait\n")
        script_wp.close()
        script_sg.write("wait\n")
        script_sg.close()
