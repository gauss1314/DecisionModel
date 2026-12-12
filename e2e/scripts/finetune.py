"""离网标签微调。

--inputs wide,seq   端到端：宽表字段 + 日级序列（主实验，默认）
--inputs seq        纯序列（消融）
--inputs wide       只读宽表的 Transformer（消融，对应"宽表上 Transformer 不如 GBDT"的现状）
--init pretrained   加载预训练权重（默认）；--init scratch 从零训练
"""

from _common import config_from, parser

from churnseq.train.finetune import run_finetune

if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--inputs", default="wide,seq", help="wide,seq | seq | wide")
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    p.add_argument("--tag", default=None, help="实验名，默认 <model.type>_<inputs>_<init>")
    p.add_argument("--seeds", default=None,
                   help="逗号分隔的种子，例如 0,1,2,3,4；每个种子单独训练，结果目录名加 _s<种子>，"
                        "之后用 compare_multiseed.py 做种子集成和配对 bootstrap")
    args = p.parse_args()
    if args.seeds is None:
        run_finetune(config_from(args), init=args.init, inputs=args.inputs, tag=args.tag)
    else:
        for s in [int(x) for x in args.seeds.split(",")]:
            cfg = config_from(args)
            cfg.seed = s
            base = args.tag or f"{cfg.model.type}_{args.inputs.replace(',', '+')}_{args.init}"
            run_finetune(cfg, init=args.init, inputs=args.inputs, tag=f"{base}_s{s}")
