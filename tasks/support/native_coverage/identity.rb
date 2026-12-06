# frozen_string_literal: true

require 'digest'
require 'rbconfig'
require 'shellwords'
require 'time'

module NativeCoverage
  # Records the checked-out tree independently of GitHub's triggering head SHA.
  class Identity
    def initialize(root, commands, environment)
      @root = root
      @commands = commands
      @environment = environment
    end

    def data
      { 'schema_version' => 1, 'created_at' => Time.now.utc.iso8601,
        'checkout_sha' => @commands.capture('git', 'rev-parse', 'HEAD'),
        'dirty' => !@commands.capture('git', 'status', '--porcelain', '--untracked-files=no').empty?,
        'github' => github }
    end

    def tools
      toolchain
    end

    private

    def github
      keys = %w[repository run_id run_attempt job event_name workflow_ref]
      values = keys.to_h { |key| [key, @environment["GITHUB_#{key.upcase}"]] }
      values.merge('pull_request' => pull_request)
    end

    def pull_request
      path = @environment['GITHUB_EVENT_PATH']
      return unless path && File.file?(path)

      pr = JSON.parse(File.read(path))['pull_request']
      return unless pr

      { 'number' => pr.fetch('number'), 'head_sha' => pr.fetch('head').fetch('sha'),
        'base_sha' => pr.fetch('base').fetch('sha') }
    end

    def toolchain
      { 'ruby' => RUBY_DESCRIPTION, 'architecture' => RbConfig::CONFIG.fetch('host_cpu'),
        'compiler' => @commands.capture(*Shellwords.split(RbConfig::CONFIG.fetch('CC')), '--version'),
        'gcov' => @commands.capture('gcov', '--version'), 'gcovr' => @commands.capture('gcovr', '--version'),
        'image' => @environment['ImageOS'], 'image_version' => @environment['ImageVersion'],
        'ruby_cflags' => RbConfig::CONFIG['CFLAGS'], 'coverage_flags' => '-O0 -g --coverage',
        'lock_sha256' => Digest::SHA256.file(File.join(@root, 'Gemfile.lock')).hexdigest,
        'source_sha256' => source_digests, 'filter' => 'ext/convolver/', 'exclusions' => [] }
    end

    def source_digests
      Dir.glob(File.join(@root, 'ext/convolver/*.{c,h,rb}')).to_h do |path|
        [path.delete_prefix("#{@root}/"), Digest::SHA256.file(path).hexdigest]
      end
    end
  end
end
