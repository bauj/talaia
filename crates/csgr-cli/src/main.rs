fn main() -> std::process::ExitCode {
    csgr_cli::run_cli(std::env::args_os()).into()
}
