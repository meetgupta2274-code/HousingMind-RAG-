# IAM for the HousingMind deployment

Access model (no root use, no long-lived admin keys, MFA everywhere):

```
meet-deployer (IAM user)                 housingmind-deployer (IAM role)
  - console password + MFA                 - trust: only meet-deployer, only with MFA < 1 h old
  - 1 access key (local CLI only)   --->   - permissions: only what the deploy needs
  - group policy: manage own MFA/keys,       (attached in the deploy step, scoped to
    assume the role, nothing else              housingmind-* resources in eu-central-1)
```

The user's access key alone can do nothing: every real action goes through the
role, and the role can only be assumed with a fresh MFA code.

| File | Attach to |
|---|---|
| `deployer-group-policy.json` | customer-managed policy `HousingMindDeployerSelf`, attached directly to user `meet-deployer` (groups are blocked on this account type) |
| `deployer-role-trust-policy.json` | trust policy of role `housingmind-deployer` (replace `<ACCOUNT_ID>`) |
| `workload-boundary-policy.json` | customer-managed policy `housingmind-workload-boundary`: permissions boundary every Terraform-made role must carry (the ceiling for Lambda, scheduler and GitHub roles) |
| `deployer-role-permissions.json` | customer-managed policy `HousingMindDeployPermissions`, attached to role `housingmind-deployer`: `housingmind-*` resources only, roles only with the boundary, never itself |

`${ACCOUNT_ID}` placeholders: filled copies for pasting are written to `.rendered/` (git-ignored).
These four are the only console-made IAM objects; everything else comes from `infra/terraform`.

Local CLI profiles (`%USERPROFILE%\.aws\config`), never the `default` profile:

```ini
[profile meet-deployer]
region = ap-south-1

[profile housingmind]
role_arn = arn:aws:iam::<ACCOUNT_ID>:role/housingmind-deployer
source_profile = meet-deployer
mfa_serial = arn:aws:iam::<ACCOUNT_ID>:mfa/<MFA_DEVICE_NAME>
role_session_name = meet-deploy
duration_seconds = 3600
region = ap-south-1
```

Region must be the account's selected region (ap-south-1). The account's managed SCPs deny
other regions, including STS `AssumeRole` sent to them. IAM user groups are also denied, so
`deployer-group-policy.json` is attached directly to the user as `HousingMindDeployerSelf`.
MFA for the user was enabled from the CLI (`aws iam create-virtual-mfa-device` +
`enable-mfa-device`), because the simplified console shows no MFA option for programmatic users.

Check: `aws sts get-caller-identity --profile housingmind` asks for the MFA code and
prints an `assumed-role/housingmind-deployer/...` ARN.
