import argparse
from config.config import load_parse_dict


def parse_args():
    parser = argparse.ArgumentParser(description='scGCImpute')

    parse_dict = load_parse_dict()

    parser.add_argument('--input_path', type=str, default=parse_dict["input_path"],
                        help='')
    parser.add_argument('--output_path', type=str, default=parse_dict["output_path"],
                        help='')
    parser.add_argument('--save_mtx_path', type=str, default=parse_dict["save_mtx_path"],
                        help='')

    parser.add_argument('--mid_dim_1', type=int, default=parse_dict["mid_dim_1"],
                        help='')
    parser.add_argument('--mid_dim_2', type=int, default=parse_dict["mid_dim_2"],
                        help='')
    parser.add_argument('--latent_dim', type=int, default=parse_dict["latent_dim"],
                        help='')
    parser.add_argument('--num_cluster', type=int, default=parse_dict["num_cluster"],
                        help='')
    parser.add_argument('--top_k', type=int, default=parse_dict["top_k"],
                        help='')
    parser.add_argument('--alpha', type=int, default=parse_dict["alpha"],
                        help='')
    parser.add_argument('--num_epoch', type=int, default=parse_dict["num_epoch"],
                        help='')
    parser.add_argument('--update_t', type=int, default=parse_dict["update_t"],
                        help='')
    parser.add_argument('--statis', type=str, default=parse_dict["statis"],
                        help='')
    parser.add_argument('--EM_iter', type=int, default=parse_dict["EM_iter"],
                        help='')

    parser.set_defaults(transpose=False,
                        testsplit=False,
                        saveweights=False,
                        sizefactors=True,
                        batchnorm=True,
                        checkcounts=True,
                        norminput=True,
                        hyper=False,
                        debug=False,
                        tensorboard=False,
                        loginput=True)

    return parser.parse_args()


