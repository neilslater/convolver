# frozen_string_literal: true

require 'English'
require 'fileutils'
require_relative 'commands'
require_relative 'policy'
require_relative 'identity'
require_relative 'summary'

module NativeCoverage
  # Persists diagnostics even when compilation, tests, reporting or policy fails.
  class Measure
    REPORT_FILES = %w[index.html cobertura.xml summary.txt summary.json data.json].freeze

    def initialize(root, commands: Commands.new(root), environment: ENV)
      @root = root
      @commands = commands
      @environment = environment
      @directory = File.join(root, 'coverage/c')
      @manifest = { 'schema_version' => 1, 'complete' => false, 'stages' => {} }
    end

    def run
      prepare
      measure
    rescue Error, JSON::ParserError, SystemCallError => e
      @manifest['error'] = e.message
    ensure
      save if File.directory?(@directory)
    end

    def success?
      @manifest['complete'] && @manifest.dig('policy', 'passed')
    end

    private

    def prepare
      FileUtils.rm_rf(@directory)
      FileUtils.mkdir_p(@directory)
      identity = Identity.new(@root, @commands, @environment)
      @manifest.merge!(identity.data)
      @manifest['toolchain'] = identity.tools
      validate_tools!
    end

    def validate_tools!
      compiler = @manifest.fetch('toolchain').fetch('compiler')
      raise Error, 'c:coverage requires a GCC Ruby build' unless compiler.match?(/gcc/i) && !compiler.match?(/clang/i)
      return if @manifest.fetch('toolchain').fetch('gcovr').match?(/\Agcovr 7\.2\b/)

      raise Error, 'c:coverage requires gcovr 7.2; review measurements before changing the toolchain'
    end

    def measure
      return unless stage('build', ruby_command('clobber', 'compile')).zero?

      record_build_flags
      stage('test', ruby_command('test'))
      return unless stage('report', report_command).zero?

      evaluate
    end

    def evaluate
      missing = REPORT_FILES.reject { |name| File.file?(File.join(@directory, name)) }
      raise Error, "Missing report outputs: #{missing.join(', ')}" unless missing.empty?

      @manifest['policy'] = Policy.new(JSON.parse(File.read(File.join(@directory, 'summary.json')))).result
      @manifest['complete'] = @manifest.fetch('stages').fetch('test').zero?
    end

    def record_build_flags
      path = File.join(@root, 'tmp', RUBY_PLATFORM, 'convolver', RUBY_VERSION, 'Makefile')
      return unless File.file?(path)

      @manifest['build_flags'] = File.readlines(path).grep(/\A(?:CFLAGS|CPPFLAGS|LDFLAGS|DLDFLAGS)\s*=/).map(&:strip)
    end

    def stage(name, arguments)
      log = File.join(@directory, "#{name}.log")
      status = @commands.run(arguments, log: log, environment: { 'CONVOLVER_NATIVE_MODE' => 'coverage' })
      @manifest.fetch('stages')[name] = status
      puts File.read(log)
      status
    end

    def ruby_command(*tasks)
      [RbConfig.ruby, '-S', 'bundle', 'exec', 'rake', *tasks]
    end

    def report_command
      ['gcovr', '--root', '.', '--filter', 'ext/convolver/', '--html-details', 'coverage/c/index.html',
       '--xml', 'coverage/c/cobertura.xml', '--txt', 'coverage/c/summary.txt',
       '--json-summary', 'coverage/c/summary.json', '--json', 'coverage/c/data.json', '--print-summary']
    end

    def save
      File.write(File.join(@directory, 'status.txt'), Summary.new(@manifest, @directory).text)
      @manifest['files'] = file_digests
      File.write(File.join(@directory, 'manifest.json'), "#{JSON.pretty_generate(@manifest)}\n")
      puts File.read(File.join(@directory, 'status.txt'))
    end

    def file_digests
      Dir.glob(File.join(@directory, '*')).select { |path| File.file?(path) }.to_h do |path|
        [File.basename(path), Digest::SHA256.file(path).hexdigest]
      end
    end
  end
end
