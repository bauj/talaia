fn main() -> std::process::ExitCode {
    talaia_cli::run_cli(std::env::args_os()).into()
}
