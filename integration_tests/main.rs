use bip300301_enforcer_integration_tests::util::{
    TestFailureCollector, TestFileRegistry,
};
use clap::Parser;
use tracing_subscriber::{filter as tracing_filter, layer::SubscriberExt};

mod block_index;
mod block_template;
mod block_template_address;
mod channel_reorg;
mod external_signer;
mod ibd;
mod integration_test;
mod mainchain_tls;
mod node_events;
mod production_periods;
mod receive_address;
mod roundtrip;
mod setup;
mod spend_unconfirmed;
mod transfer_many;
mod unknown_withdrawal;
mod util;
mod wallet_sync;

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    test_args: libtest_mimic::Arguments,
}

/// Saturating predecessor of a log level
fn saturating_pred_level(log_level: tracing::Level) -> tracing::Level {
    match log_level {
        tracing::Level::TRACE => tracing::Level::DEBUG,
        tracing::Level::DEBUG => tracing::Level::INFO,
        tracing::Level::INFO => tracing::Level::WARN,
        tracing::Level::WARN => tracing::Level::ERROR,
        tracing::Level::ERROR => tracing::Level::ERROR,
    }
}

/// The empty string target `""` can be used to set a default level.
fn targets_directive_str<'a, Targets>(targets: Targets) -> String
where
    Targets: IntoIterator<Item = (&'a str, tracing::Level)>,
{
    targets
        .into_iter()
        .map(|(target, level)| {
            let level = level.as_str().to_ascii_lowercase();
            if target.is_empty() {
                level
            } else {
                format!("{target}={level}")
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

// Configure logger.
fn set_tracing_subscriber(log_level: tracing::Level) -> anyhow::Result<()> {
    let targets_filter = {
        let default_directives_str = targets_directive_str([
            ("", saturating_pred_level(log_level)),
            ("bip300301_enforcer_integration_tests", log_level),
            ("integration_tests", log_level),
        ]);
        let directives_str =
            match std::env::var(tracing_filter::EnvFilter::DEFAULT_ENV) {
                Ok(env_directives) => {
                    format!("{default_directives_str},{env_directives}")
                }
                Err(std::env::VarError::NotPresent) => default_directives_str,
                Err(err) => return Err(err.into()),
            };
        tracing_filter::EnvFilter::builder().parse(directives_str)?
    };
    let indicatif_layer = tracing_indicatif::IndicatifLayer::new();
    let stdout_layer = tracing_subscriber::fmt::layer()
        .compact()
        .with_file(false)
        .with_line_number(false)
        .with_writer(indicatif_layer.get_stderr_writer());
    let tracing_subscriber = tracing_subscriber::registry()
        .with(targets_filter)
        .with(stdout_layer)
        .with(indicatif_layer);
    tracing::subscriber::set_global_default(tracing_subscriber).map_err(|err| {
        anyhow::anyhow!("setting default subscriber failed: {err:#}")
    })
}

/// Written to the repo root by `scripts/setup_integration_tests.sh`. Resolved
/// relative to the working directory, walking up through parent directories, so
/// it is found from anywhere within the repo.
const DEFAULT_ENV_FILE: &str = "integrationtests.env";

/// Env files are a convenience only: setting the variables in the environment
/// works just as well, and takes precedence over [`DEFAULT_ENV_FILE`].
///
/// `TRUTHCOIN_INTEGRATION_TEST_ENV` names an env file to load instead. That one
/// was asked for explicitly, so it must exist, and its values do override the
/// environment.
fn load_env_file() -> anyhow::Result<()> {
    if let Some(env_filepath) =
        std::env::var_os("TRUTHCOIN_INTEGRATION_TEST_ENV")
    {
        let env_filepath: &std::path::Path = env_filepath.as_ref();
        tracing::info!("Adding env vars from `{}`", env_filepath.display());
        dotenvy::from_filename_override(env_filepath)?;
        return Ok(());
    }
    match dotenvy::from_filename(DEFAULT_ENV_FILE) {
        Ok(path) => {
            tracing::info!("Adding env vars from `{}`", path.display());
            Ok(())
        }
        Err(err) if err.not_found() => {
            tracing::debug!(
                "No `{DEFAULT_ENV_FILE}`; \
                 expecting the environment to be set by other means"
            );
            Ok(())
        }
        Err(err) => Err(err.into()),
    }
}

const STACK_SIZE: usize = 32 * 1024 * 1024;

fn main() -> anyhow::Result<std::process::ExitCode> {
    // Set minimum stack size for all spawned threads (including
    // those created by the enforcer's run_blocking via std::thread::spawn)
    // SAFETY: called at the very start of main before any threads are
    // spawned, so no concurrent access to the environment.
    unsafe {
        std::env::set_var("RUST_MIN_STACK", STACK_SIZE.to_string());
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_stack_size(STACK_SIZE)
        .build()?;

    runtime.block_on(async_main())
}

async fn async_main() -> anyhow::Result<std::process::ExitCode> {
    // Parse command line arguments
    let args = Cli::parse();
    let () = set_tracing_subscriber(tracing::Level::DEBUG)?;
    let rt_handle = tokio::runtime::Handle::current();
    // Read env vars
    let () = load_env_file()?;

    // Create a list of tests
    let mut tests = Vec::<libtest_mimic::Trial>::new();
    let file_registry = TestFileRegistry::new();
    let failure_collector = TestFailureCollector::new();
    tests.extend(
        integration_test::tests(
            util::BinPaths::default(),
            file_registry,
            failure_collector,
        )
        .into_iter()
        .map(|trial| trial.run_blocking(rt_handle.clone())),
    );
    // Run all tests and exit the application appropriatly.
    let exit_code = libtest_mimic::run(&args.test_args, tests).exit_code();
    Ok(exit_code)
}
