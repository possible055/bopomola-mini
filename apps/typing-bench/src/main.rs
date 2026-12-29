mod continuous;
mod driver;
mod plan;
mod session;
#[allow(dead_code)]
#[path = "../../host/src/simplified.rs"]
mod simplified;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("run") => session::run(&args[1..]),
        Some("continuous") => session::continuous(&args[1..]),
        Some("drive") => driver::drive(&args[1..]),
        _ => Err(concat!(
            "usage: typing-bench run --dataset FILE --out DIR [--a SPEC] [--b SPEC]... [--sentences N] [--rounds N]\n",
            "         [--interval-ms N] [--seed N] [--profile chat|formal] [--learning off|fresh]\n",
            "       typing-bench continuous standard|eten|pinyin|shuangpin chat|formal traditional|simplified|regional INTERVAL_MS [off|C|D|E]\n",
            "  Zhuyin uses traditional output and Enter; zh-Hans Pinyin TSV uses simplified output and Space.\n",
            "  Learning defaults to fresh per host for Zhuyin and off for Pinyin. Use --learning off to disable it for all arms.\n",
            "  SPEC is a comma-separated list of backend=onednn|rust|int8, threads=1|2, asset=speed|memory and kit=DIR.\n",
            "  Anything left out keeps the product default, and kit defaults to this program's folder.\n",
            "  An upstream v1.3.2 or v1.4.0 kit takes only asset=. Including one disables host traces for all arms.\n",
            "  Each --b adds another build or setting to compare with A, named B, C and so on. The order is A B C, then\n",
            "  C B A, and so on, with a new host for each.",
        )
        .to_string()),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
